import asyncio
import json
import os
import shutil
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from pydantic import BaseModel, ConfigDict, SecretStr
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import event, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.schema import CreateSchema, DropSchema

from litellm.constants import FLEET_MODEL_OWNERSHIP_FIELD
from litellm.proxy.control_plane.app import create_app
from litellm.proxy.control_plane.auth.jwt import SessionTokenCodec
from litellm.proxy.control_plane.auth.rbac import (
    ADMIN_ROLE,
    VIEWER_ROLE,
    RoleDefinition,
    RolePolicy,
    Scope,
    build_policy,
    build_principal,
)
from litellm.proxy.control_plane.container import build_container
from litellm.proxy.control_plane.dataplanes.client import HttpTransport
from litellm.proxy.control_plane.settings import ControlPlaneSettings
from litellm.proxy.control_plane.store.migrate import (
    ADVISORY_LOCK,
    VERSION_TABLE,
    database_url,
    engine_for,
    head_revision,
    migrate,
    migration_config,
)
from litellm.proxy.control_plane.store.models import Change, Entry, revision_key
from litellm.proxy.control_plane.store.postgres import PostgresStore
from litellm.proxy.control_plane.store.schema import dataplanes, metadata
from litellm.proxy.control_plane.store.stream import ConfigStream, RedisStream
from litellm.types.proxy.control_plane.fleet import FleetTeamStatus, ManagedFleetTeam
from litellm.types.proxy.control_plane.fleet_keys import FleetKeyStatus, RegionalFleetKey
from litellm.types.proxy.management_endpoints.key_requests import UpdateKeyRequest

MASTER_KEY: Final = "01234567890123456789012345678901"


class Licensed:
    def is_premium(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class Services:
    url: SecretStr
    redis_url: SecretStr
    stream_name: str


@pytest_asyncio.fixture
async def services() -> AsyncIterator[Services]:
    harness_managed: Final = "INTEGRATION_RUN_ID" in os.environ
    url: Final = os.environ.get("CONTROL_PLANE_TEST_DATABASE_URL") or (
        os.environ["DATABASE_URL"] if harness_managed else None
    )
    if url is None:
        pytest.skip("Set CONTROL_PLANE_TEST_DATABASE_URL to a dedicated disposable Postgres database.")
    redis_host: Final = os.environ.get("REDIS_HOST", "127.0.0.1") if harness_managed else "127.0.0.1"
    redis_port: Final = os.environ.get("REDIS_PORT", "6379") if harness_managed else "6379"
    redis_url: Final = os.environ.get("CONTROL_PLANE_TEST_REDIS_URL", f"redis://{redis_host}:{redis_port}/0")
    engine: Final = engine_for(SecretStr(url))
    redis: Final = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=2)
    schema: Final = "cp_test_" + uuid4().hex
    stream_name: Final = "litellm:control_plane:test:" + uuid4().hex
    try:
        async with engine.connect() as probe:
            await probe.execute(text("SELECT 1"))
        await redis.ping()
    except (SQLAlchemyError, RedisError, OSError) as error:
        await redis.aclose()
        await engine.dispose()
        if harness_managed:
            raise
        pytest.skip(f"Local control-plane services unavailable ({type(error).__name__}).")
    try:
        async with engine.begin() as connection:
            await connection.execute(CreateSchema(schema))
        isolated: Final = make_url(database_url(SecretStr(url))).update_query_dict(
            {"options": "-csearch_path=" + schema}
        )
        yield Services(SecretStr(isolated.render_as_string(hide_password=False)), SecretStr(redis_url), stream_name)
    finally:
        await redis.delete(stream_name)
        await redis.aclose()
        async with engine.begin() as cleanup:
            await cleanup.execute(DropSchema(schema, cascade=True, if_exists=True))
        await engine.dispose()


@pytest.mark.asyncio
async def test_migrations_are_idempotent_schema_version_matches_and_metadata_has_no_autogenerate_diff(
    services: Services,
) -> None:
    store: Final = PostgresStore.build(services.url)
    try:
        assert not await store.current()
        async with store.engine.connect() as empty:
            assert await empty.run_sync(lambda sync: inspect(sync).get_table_names()) == []
        await asyncio.to_thread(migrate, services.url)
        assert await store.current()
        await asyncio.to_thread(migrate, services.url)
        assert await store.current()
        async with store.engine.connect() as connection:
            differences: Final = await connection.run_sync(
                lambda sync: compare_metadata(
                    MigrationContext.configure(sync, opts={"version_table": VERSION_TABLE}), metadata
                )
            )
            for _ in range(8):
                assert await connection.scalar(text("SELECT CAST(:number AS integer)"), {"number": 1}) == 1
            assert await connection.scalar(text("SELECT COUNT(*) FROM pg_prepared_statements")) == 0
        assert differences == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_pending_revisions_run_in_order_and_each_commits_independently(
    services: Services, tmp_path: Path
) -> None:
    config: Final = migration_config()
    source: Final = config.get_main_option("script_location")
    assert source is not None
    scripts: Final = tmp_path / "migrations"
    shutil.copytree(source, scripts)
    (scripts / "versions" / "probe.py").write_text(
        f'from alembic import op\nrevision = "probe"\ndown_revision = "{head_revision()}"\n'
        'def upgrade():\n    op.execute("CREATE TABLE ordering_probe AS SELECT COUNT(*) AS count FROM control_plane_roles")\n'
    )
    (scripts / "versions" / "failure.py").write_text(
        'from alembic import op\nrevision = "failure"\ndown_revision = "probe"\n'
        'def upgrade():\n    op.execute("CREATE TABLE rolled_back (value TEXT)")\n    raise RuntimeError("planned migration failure")\n'
    )
    config.set_main_option("script_location", str(scripts))
    config.attributes["database_url"] = services.url
    with pytest.raises(RuntimeError, match="planned migration failure"):
        await asyncio.to_thread(command.upgrade, config, "head")
    store: Final = PostgresStore.build(services.url)
    try:
        async with store.engine.connect() as connection:
            assert await connection.scalar(text("SELECT count FROM ordering_probe")) == 0
            assert await connection.scalar(text("SELECT version_num FROM control_plane_alembic_version")) == "probe"
            assert not await connection.run_sync(lambda sync: inspect(sync).has_table("rolled_back"))
        assert not await store.current()
    finally:
        await store.close()


async def eventually(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(30):
        while not predicate():
            await asyncio.sleep(0)


class _RegionalBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_budget: float | None = None
    budget_duration: str | None = "7d"


@dataclass
class _RegionalTeams:
    budgets: dict[str, _RegionalBudget] = field(
        default_factory=lambda: {"east.test": _RegionalBudget(), "west.test": _RegionalBudget()}
    )
    down: set[str] = field(default_factory=set)
    read_failures: dict[str, tuple[int, dict[str, object]]] = field(default_factory=dict)
    write_failures: dict[str, int | type[httpx.HTTPError]] = field(default_factory=dict)
    writes: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    team_ids: dict[str, str] = field(default_factory=dict)
    pause_after_commit: bool = False
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    slow_read: str | None = None
    slow_read_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_read: asyncio.Event = field(default_factory=asyncio.Event)
    west_read_started: asyncio.Event = field(default_factory=asyncio.Event)
    slow_write: str | None = None
    slow_write_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_write: asyncio.Event = field(default_factory=asyncio.Event)
    deletes: list[str] = field(default_factory=list)

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        params: Sequence[tuple[str, str]] | None = None,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float,
    ) -> AsyncIterator[httpx.Response]:
        request: Final = httpx.Request(method, url, params=params, headers=headers)
        host: Final = request.url.host
        path: Final = request.url.path
        region: Final = host.removeprefix("new-").removesuffix(".test")
        assert request.headers["Authorization"] == f"Bearer sk-{region}"
        if host in self.down:
            raise httpx.ConnectError("regional proxy stopped", request=request)
        if path == "/v2/team/list":
            assert method == "GET"
            assert request.url.params["team_alias"] == "engineering"
            assert request.url.params["sort_by"] == "team_id"
            yield httpx.Response(
                200,
                json={
                    "teams": [
                        {"team_id": f"{region}-unrelated", "team_alias": "engineering-tools"},
                        {"team_id": self.team_ids.get(host, f"{region}-team"), "team_alias": "engineering"},
                    ],
                    "total_pages": 1,
                },
                request=request,
            )
        elif path == "/team/info":
            assert method == "GET"
            assert request.url.params["team_id"] == f"{region}-team"
            if host == self.slow_read:
                self.slow_read_started.set()
                await self.release_read.wait()
            if host == "west.test":
                self.west_read_started.set()
            status, body = self.read_failures.get(host, (200, {"team_info": self.budgets[host].model_dump()}))
            yield httpx.Response(status, json=body, request=request)
        elif path == "/team/delete":
            assert method == "POST" and json == {"team_ids": [f"{region}-team"]}
            self.deletes.append(host)
            yield httpx.Response(200 if self.budgets.pop(host, None) else 404, json={}, request=request)
        else:
            assert path == "/team/update" and method == "POST" and json is not None
            assert json["team_id"] == f"{region}-team"
            failure: Final = self.write_failures.get(host)
            if isinstance(failure, int):
                yield httpx.Response(failure, request=request)
                return
            if failure is not None:
                raise failure("regional write failed", request=request)
            if host == self.slow_write:
                self.slow_write_started.set()
                await self.release_write.wait()
            self.writes.append((host, json))
            self.budgets[host] = _RegionalBudget.model_validate({**self.budgets[host].model_dump(), **json})
            if self.pause_after_commit:
                self.committed.set()
                await self.release.wait()
            yield httpx.Response(200, json={"team_id": f"{region}-team"}, request=request)


def _fleet_settings(services: Services) -> ControlPlaneSettings:
    return ControlPlaneSettings.model_validate(
        {
            "LITELLM_MASTER_KEY": MASTER_KEY,
            "database_url": services.url,
            "redis_url": services.redis_url,
            "CONTROL_PLANE_SALT_KEY": "integration-encryption-key",
            "config_stream": services.stream_name,
            "audit_sinks": (),
            "dataplane_retry_attempts": 1,
            "dataplanes": {
                "east": {"url": "https://east.test", "service_token": {"token": "sk-east"}},
                "west": {"url": "https://west.test", "service_token": {"token": "sk-west"}},
            },
        }
    )


@asynccontextmanager
async def _fleet_replica(settings: ControlPlaneSettings, edge: HttpTransport) -> AsyncIterator[httpx.AsyncClient]:
    app: Final = create_app(build_container(settings, transport=edge), Licensed())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control",
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
        ) as client,
    ):
        yield client


_FLEET: Final = "/api/v1/fleet/teams"
_ADOPT: Final = {"team_alias": "engineering", "dataplanes": ["east", "west"]}


async def _adopt(client: httpx.AsyncClient) -> str:
    response: Final = await client.post(f"{_FLEET}/adopt", json=_ADOPT)
    assert response.status_code == 200, response.text
    return f"{_FLEET}/{ManagedFleetTeam.model_validate(response.json()).fleet_team_id}"


async def _put(client: httpx.AsyncClient, path: str, budget: float) -> ManagedFleetTeam:
    response: Final = await client.put(path, json={"max_budget": budget, "budget_duration": "7d"})
    assert response.status_code == 200, response.text
    return ManagedFleetTeam.model_validate(response.json())


async def _wait_status(client: httpx.AsyncClient, path: str, revision: str, states: tuple[str, ...]) -> FleetTeamStatus:
    async with asyncio.timeout(20):
        while True:
            response: Final = await client.get(f"{path}/status")
            assert response.status_code == 200, response.text
            status: Final = FleetTeamStatus.model_validate(response.json())
            if tuple(target.state for target in status.dataplanes) == states and all(
                target.desired_revision == revision for target in status.dataplanes
            ):
                return status
            await asyncio.sleep(0.025)


@pytest.mark.asyncio
async def test_admin_can_adopt_and_update_managed_team_only_with_access_to_all_targets(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    settings: Final = _fleet_settings(services)
    policy: Final = build_policy({})
    assert isinstance(policy, RolePolicy)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(minutes=5), policy)
    admin: Final = build_principal(policy, "admin", None, frozenset({ADMIN_ROLE}), None, frozenset(), "session")
    restricted_admin: Final = build_principal(
        policy, "restricted-admin", None, frozenset({ADMIN_ROLE}), None, frozenset({"east"}), "session"
    )
    headers: Final = {"Authorization": f"Bearer {codec.mint(restricted_admin)}"}
    async with _fleet_replica(settings, edge) as client:
        client.headers["Authorization"] = f"Bearer {codec.mint(admin)}"
        path: Final = await _adopt(client)
        for lookup in (path, f"{_FLEET}/missing"):
            read: Final = await client.get(f"{lookup}/status", headers=headers)
            write: Final = await client.put(lookup, json={"max_budget": 1}, headers=headers)
            assert (read.status_code, read.json()) == (write.status_code, write.json())
            assert read.status_code == 404, read.text
        assert edge.writes == []
        changed: Final = await _put(client, path, 10)
        status: Final = await _wait_status(client, path, changed.revision, ("applied", "applied"))
        assert status.desired is not None and status.desired.max_budget == 10


@pytest.mark.asyncio
async def test_fleet_team_recovers_an_offline_dataplane_and_repairs_local_drift(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        edge.down.add("west.test")
        refused: Final = await client.post(f"{_FLEET}/adopt", json=_ADOPT)
        assert refused.status_code == 409, refused.text
        assert refused.json()["conflicts"] == [
            {"dataplane_id": "west", "reason": "unreachable after 1 attempt(s): ConnectError"}
        ]
        edge.down.clear()
        path: Final = await _adopt(client)
        duplicate: Final = await client.post(f"{_FLEET}/adopt", json=_ADOPT)
        assert duplicate.status_code == 409, duplicate.text
        assert sorted(conflict["dataplane_id"] for conflict in duplicate.json()["conflicts"]) == ["east", "west"]
        edge.down.add("west.test")
        changed: Final = await _put(client, path, 0)
        partial: Final = await _wait_status(client, path, changed.revision, ("applied", "unreachable"))
        assert partial.dataplanes[0].applied_revision == changed.revision
        assert partial.dataplanes[1].applied_revision is None
        assert partial.dataplanes[1].last_error == "unreachable after 1 attempt(s): ConnectError"
        edge.down.clear()
        recovered: Final = await _wait_status(client, path, changed.revision, ("applied", "applied"))
        assert recovered.dataplanes[1].applied_revision == changed.revision
        assert recovered.dataplanes[1].last_error is None
        edge.budgets["east.test"] = _RegionalBudget(max_budget=90)
        drifted: Final = await _wait_status(client, path, changed.revision, ("drifted", "applied"))
        assert drifted.dataplanes[0].applied_revision == changed.revision
        assert edge.budgets["east.test"].max_budget == 90
        assert edge.writes == [
            ("east.test", {"team_id": "east-team", "max_budget": 0}),
            ("west.test", {"team_id": "west-team", "max_budget": 0}),
        ]
        repaired: Final = await _wait_status(client, path, changed.revision, ("applied", "applied"))
        assert repaired.dataplanes[0].applied_revision == changed.revision
        assert edge.budgets["east.test"].max_budget == 0
        assert edge.writes.count(("east.test", {"team_id": "east-team", "max_budget": 0})) == 2


@pytest.mark.asyncio
async def test_fleet_team_delete_removes_the_team_on_every_dataplane_and_reports_deleted(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 10)
        await _wait_status(client, path, changed.revision, ("applied", "applied"))
        edge.down.add("west.test")
        deleting: Final = await client.delete(path)
        assert deleting.status_code == 202, deleting.text
        accepted: Final = FleetTeamStatus.model_validate(deleting.json())
        assert (accepted.deleted, accepted.desired) == (True, None)
        assert accepted.revision != changed.revision
        await _wait_status(client, path, accepted.revision, ("deleted", "unreachable"))
        assert set(edge.budgets) == {"west.test"}
        repeated: Final = await client.delete(path)
        assert repeated.status_code == 202, repeated.text
        assert repeated.json()["revision"] == accepted.revision
        refused: Final = await client.put(path, json={"max_budget": 1})
        assert refused.status_code == 409, refused.text
        edge.down.clear()
        await _wait_status(client, path, accepted.revision, ("deleted", "deleted"))
        assert edge.budgets == {}
        assert sorted(edge.deletes) == ["east.test", "west.test"]
        audit: Final = await client.get("/api/v1/audit")
        assert audit.status_code == 200, audit.text
        assert audit.text.count("/team/delete") >= 2
        released: Final = await client.post(f"{path}/release")
        assert released.status_code == 200, released.text
        assert released.json() == {"remaining": []}
        forgotten: Final = await client.get(f"{path}/status")
        assert forgotten.status_code == 404, forgotten.text


class _RegionalDeployment(BaseModel, frozen=True):
    model_name: str
    litellm_params: dict[str, object]
    team_id: str | None = None
    team_public_model_name: str | None = None


@dataclass
class _RegionalModels:
    rows: dict[tuple[str, str], _RegionalDeployment] = field(default_factory=dict)
    create_attempts: list[tuple[str, str]] = field(default_factory=list)
    update_attempts: list[tuple[str, str]] = field(default_factory=list)
    ownership: dict[tuple[str, str], str] = field(default_factory=dict)
    offline: set[str] = field(default_factory=set)
    lose_first_create_response: bool = False
    slow_read: str | None = None
    slow_read_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_read: asyncio.Event = field(default_factory=asyncio.Event)

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        params: Sequence[tuple[str, str]] | None = None,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float,
    ) -> AsyncIterator[httpx.Response]:
        request: Final = httpx.Request(method, url, params=params, headers=headers)
        host: Final = request.url.host
        assert request.headers["Authorization"] == f"Bearer sk-{host.removesuffix('.test')}"
        if host in self.offline:
            raise httpx.ConnectError("proxy stopped", request=request)
        path: Final = request.url.path
        if method == "GET" and path == "/model/info":
            yield httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "model_name": row.model_name,
                            "model_info": {
                                "id": model_id,
                                "team_id": row.team_id,
                                "team_public_model_name": row.team_public_model_name,
                            },
                        }
                        for (region, model_id), row in self.rows.items()
                        if region == host
                    ]
                },
                request=request,
            )
            return
        assert json is not None
        if method == "POST" and path.endswith("/fleet/compare"):
            key: Final = (host, path.split("/")[2])
            actual: Final = self.rows.get(key)
            if host == self.slow_read:
                self.slow_read_started.set()
                await self.release_read.wait()
            desired: Final = json.get("desired")
            desired_fields: Final = desired if isinstance(desired, dict) else {}
            managed_params: Final = {
                **desired_fields.get("litellm_params", {}),
                **{k: desired_fields[k] for k in ("tpm", "rpm") if k in desired_fields},
            }
            yield httpx.Response(
                200,
                json={
                    "exists": actual is not None,
                    "ownership_matches": key in self.ownership and self.ownership[key] == json.get("ownership_marker"),
                    "name_differs": bool(
                        actual
                        and desired_fields
                        and (actual.team_public_model_name or actual.model_name) != desired_fields["model_name"]
                    ),
                    "differing_params": [
                        k for k, value in managed_params.items() if actual and actual.litellm_params.get(k) != value
                    ],
                },
                request=request,
            )
        elif method == "POST" and path == "/model/delete":
            assert json.keys() == {"id"}
            yield httpx.Response(200 if self.rows.pop((host, str(json["id"])), None) else 400, json={}, request=request)
        elif method == "POST" and path == "/model/new":
            info: Final = json["model_info"]
            assert isinstance(info, dict)
            created: Final = (host, info["id"])
            self.create_attempts.append(created)
            assert created not in self.rows
            self.rows[created] = _RegionalDeployment.model_validate(json)
            marker: Final = info.get(FLEET_MODEL_OWNERSHIP_FIELD)
            if isinstance(marker, str):
                self.ownership[created] = marker
            if self.lose_first_create_response:
                self.lose_first_create_response = False
                raise httpx.ReadError("lost reply after committing create", request=request)
            yield httpx.Response(200, json={}, request=request)
        else:
            assert method == "PATCH" and path.endswith("/update")
            updated: Final = (host, path.split("/")[2])
            self.update_attempts.append(updated)
            current: Final = self.rows[updated]
            changes: Final = json.get("litellm_params", {})
            assert isinstance(changes, dict)
            removals: Final = json.get("litellm_params_to_remove", ())
            assert isinstance(removals, (tuple, list))
            self.rows[updated] = _RegionalDeployment.model_validate(
                {
                    "model_name": json.get("model_name", current.model_name),
                    "litellm_params": {
                        **{k: v for k, v in current.litellm_params.items() if k not in removals},
                        **changes,
                    },
                }
            )
            yield httpx.Response(200, json={}, request=request)


_MODELS: Final = "/api/v1/fleet/models"
_MODEL: Final = f"{_MODELS}/example"
_MODEL_BODY: Final = {
    "model_name": "example-chat",
    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "os.environ/EXAMPLE_API_KEY"},
    "tpm": 100,
    "rpm": 20,
    "dataplanes": ["east", "west"],
}


async def _wait_model(
    client: httpx.AsyncClient, revision: str, states: tuple[str, ...], *, path: str = _MODEL
) -> dict[str, object]:
    async def read_matching_status() -> dict[str, object] | None:
        result: Final = await client.get(f"{path}/status")
        assert result.status_code == 200, result.text
        parsed: Final = result.json()
        if parsed["revision"] == revision and tuple(t["state"] for t in parsed["dataplanes"]) == states:
            assert "EXAMPLE_API_KEY" not in result.text
            return parsed
        return None

    async with asyncio.timeout(20):
        while True:
            if (status := await read_matching_status()) is not None:
                return status
            await asyncio.sleep(0.025)


@pytest.mark.asyncio
async def test_fleet_model_put_can_supersede_revision_during_regional_compare(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalModels(slow_read="east.test")
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        payload: Final = {**_MODEL_BODY, "dataplanes": ["east"]}
        initial: Final = await client.put(_MODEL, json=payload)
        assert initial.status_code == 200, initial.text
        await asyncio.wait_for(edge.slow_read_started.wait(), timeout=10)
        try:
            async with asyncio.timeout(5):
                latest: Final = await client.put(_MODEL, json={**payload, "tpm": 200})
            assert latest.status_code == 200, latest.text
            assert latest.json()["revision"] != initial.json()["revision"]
            assert edge.create_attempts == []
        finally:
            edge.release_read.set()
        await _wait_model(client, latest.json()["revision"], ("applied",))
        assert edge.create_attempts == [("east.test", "fleet-example")]
        assert edge.rows[("east.test", "fleet-example")].litellm_params["tpm"] == 200


@pytest.mark.asyncio
async def test_fleet_model_readoption_repairs_only_the_same_regional_model(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalModels()
    settings: Final = _fleet_settings(services).model_copy(update={"dataplanes": {}})
    async with _fleet_replica(settings, edge) as client:
        for region in ("east", "west"):
            registered: Final = await client.put(
                f"/api/v1/dataplanes/{region}",
                json={"url": f"https://{region}.test", "service_token": {"token": f"sk-{region}"}},
            )
            assert registered.status_code == 200, registered.text
        saved: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert saved.status_code == 200, saved.text
        revision: Final = saved.json()["revision"]
        await _wait_model(client, revision, ("applied", "applied"))
        new_region: Final = "new-west"
        moved: Final = await client.put(
            "/api/v1/dataplanes/west",
            json={"url": f"https://{new_region}.test", "service_token": {"token": f"sk-{new_region}"}},
        )
        assert moved.status_code == 200, moved.text
        await _wait_model(client, revision, ("applied", "unreachable"))

        other: Final = ("new-west.test", "other-id")
        regional: Final = _RegionalDeployment(model_name="example-chat", litellm_params={"tpm": 1})
        edge.rows[other] = regional
        payload: Final = {"fleet_model_id": "example", "model_name": "example-chat", "dataplanes": ["west"]}
        refused: Final = await client.post(f"{_MODELS}/adopt", json=payload)
        assert refused.status_code == 409, refused.text
        assert refused.json()["conflicts"] == [
            {"dataplane_id": "west", "reason": "Existing model link does not match."}
        ]
        assert edge.rows.pop(other) == regional
        replacement: Final = ("new-west.test", "fleet-example")
        edge.rows[replacement] = regional
        repaired: Final = await client.post(f"{_MODELS}/adopt", json=payload)
        assert repaired.status_code == 200, repaired.text
        assert repaired.json() == saved.json()
        await _wait_model(client, revision, ("applied", "applied"))
        assert edge.rows[replacement] == edge.rows[("east.test", "fleet-example")]
        assert sorted(edge.create_attempts) == [("east.test", "fleet-example"), ("west.test", "fleet-example")]


@pytest.mark.asyncio
async def test_fleet_model_rechecks_after_a_lost_create_reply_and_repairs_regional_drift(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    east: Final = ("east.test", "fleet-example")
    west: Final = ("west.test", "fleet-example")
    edge: Final = _RegionalModels(offline={"west.test"}, lose_first_create_response=True)
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        response: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert response.status_code == 200, response.text
        revision: Final = response.json()["revision"]
        await _wait_model(client, revision, ("applied", "unreachable"))
        assert set(edge.rows) == {east}
        edge.offline.clear()
        await _wait_model(client, revision, ("applied", "applied"))
        assert sorted(edge.create_attempts) == [east, west]
        assert edge.rows[east] == edge.rows[west]
        edge.rows[east] = edge.rows[east].model_copy(
            update={"litellm_params": {**edge.rows[east].litellm_params, "tpm": 200, "temperature": 0}}
        )
        await _wait_model(client, revision, ("drifted", "applied"))
        await _wait_model(client, revision, ("applied", "applied"))
        assert edge.rows[east].litellm_params == {
            "model": "openai/gpt-4.1",
            "api_key": "os.environ/EXAMPLE_API_KEY",
            "rpm": 20,
            "tpm": 100,
            "temperature": 0,
        }
        updated: Final = await client.put(_MODEL, json={**_MODEL_BODY, "dataplanes": ["east"], "tpm": 0, "rpm": None})
        assert updated.status_code == 200, updated.text
        await _wait_model(client, updated.json()["revision"], ("applied", "deleted"))
        assert edge.rows[east].litellm_params["tpm"] == 0
        assert "rpm" not in edge.rows[east].litellm_params
        assert west not in edge.rows


@pytest.mark.asyncio
async def test_define_fleet_model_rejects_existing_id_without_retiring_targets(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalModels()
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        saved: Final = await client.put(_MODEL, params={"create_only": "true"}, json=_MODEL_BODY)
        assert saved.status_code == 200, saved.text
        await _wait_model(client, saved.json()["revision"], ("applied", "applied"))
        before: Final = await client.get(f"{_MODEL}/desired")
        assert before.status_code == 200, before.text
        duplicate: Final = await client.put(
            _MODEL, params={"create_only": "true"}, json={**_MODEL_BODY, "model_name": "other", "dataplanes": ["east"]}
        )
        assert duplicate.status_code == 409, duplicate.text
        assert duplicate.json()["type"] == "urn:litellm:error:fleet-model-id-exists"
        after: Final = await client.get(f"{_MODEL}/desired")
        assert after.status_code == 200, after.text
        assert after.json() == before.json()
        assert set(edge.rows) == {("east.test", "fleet-example"), ("west.test", "fleet-example")}


@pytest.mark.asyncio
async def test_fleet_model_revision_precondition_preserves_new_targets_and_is_optional(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalModels()
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        east_only: Final = {**_MODEL_BODY, "dataplanes": ["east"]}
        created: Final = (await client.put(_MODEL, json=east_only)).raise_for_status().json()
        expanded: Final = await client.put(_MODEL, json={**_MODEL_BODY, "expected_revision": created["revision"]})
        assert expanded.status_code == 200, expanded.text
        await _wait_model(client, expanded.json()["revision"], ("applied", "applied"))

        stale: Final = await client.put(_MODEL, json={**east_only, "rpm": 25, "expected_revision": created["revision"]})
        assert stale.status_code == 409, stale.text
        assert stale.headers["content-type"] == "application/problem+json"
        assert stale.json()["type"] == "urn:litellm:error:fleet-revision-conflict"
        unchanged: Final = (await client.get(f"{_MODEL}/desired")).raise_for_status().json()
        assert unchanged["revision"] == expanded.json()["revision"]
        assert unchanged["dataplanes"] == ["east", "west"]
        assert set(edge.rows) == {("east.test", "fleet-example"), ("west.test", "fleet-example")}

        legacy: Final = await client.put(_MODEL, json={**east_only, "rpm": 25})
        assert legacy.status_code == 200, legacy.text
        await _wait_model(client, legacy.json()["revision"], ("applied", "deleted"))


@pytest.mark.asyncio
async def test_fleet_model_release_keeps_the_deployment_and_delete_removes_the_rest(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalModels()
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        saved: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert saved.status_code == 200, saved.text
        await _wait_model(client, saved.json()["revision"], ("applied", "applied"))
        west: Final = ("west.test", "fleet-example")
        kept: Final = edge.rows[west]
        released: Final = await client.post(f"{_MODEL}/release", json={"dataplanes": ["west"]})
        assert released.status_code == 200, released.text
        assert released.json() == {"remaining": ["east"]}
        stale: Final = await client.put(_MODEL, json={**_MODEL_BODY, "expected_revision": saved.json()["revision"]})
        assert stale.status_code == 409, stale.text
        assert stale.json()["type"] == "urn:litellm:error:fleet-revision-conflict"
        remaining: Final = (await client.get(f"{_MODEL}/desired")).raise_for_status().json()
        assert remaining["dataplanes"] == ["east"]
        await _wait_model(client, remaining["revision"], ("applied",))
        deleting: Final = await client.delete(_MODEL)
        assert deleting.status_code == 202, deleting.text
        accepted: Final = deleting.json()
        assert accepted["deleted"] is True
        assert [target["dataplane_id"] for target in accepted["dataplanes"]] == ["east"]
        await _wait_model(client, accepted["revision"], ("deleted",))
        assert edge.rows == {west: kept}
        listing: Final = await client.get(f"{_MODELS}/managed")
        assert listing.status_code == 200, listing.text
        assert listing.json() == [
            {
                "fleet_model_id": "example",
                "model_name": "example-chat",
                "revision": accepted["revision"],
                "tpm": None,
                "rpm": None,
                "deleted": True,
                "dataplanes": [],
            }
        ]
        reused: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert reused.status_code == 409, reused.text
        forgotten: Final = await client.post(f"{_MODEL}/release")
        assert forgotten.status_code == 200, forgotten.text
        assert forgotten.json() == {"remaining": []}
        missing: Final = await client.get(f"{_MODEL}/status")
        assert missing.status_code == 404, missing.text
        forgotten_edit: Final = await client.put(
            _MODEL, json={**_MODEL_BODY, "expected_revision": accepted["revision"]}
        )
        assert forgotten_edit.status_code == 409, forgotten_edit.text
        assert forgotten_edit.json()["type"] == "urn:litellm:error:fleet-revision-conflict"
        assert edge.rows == {west: kept}


@pytest.mark.asyncio
async def test_fleet_retired_target_stays_hidden_from_principals_bound_to_other_dataplanes(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    settings: Final = _fleet_settings(services)
    policy: Final = build_policy({})
    assert isinstance(policy, RolePolicy)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(minutes=5), policy)
    east_admin: Final = build_principal(
        policy, "east-admin", None, frozenset({ADMIN_ROLE}), None, frozenset({"east"}), "session"
    )
    west: Final = ("west.test", "fleet-example")
    edge: Final = _RegionalModels()
    async with _fleet_replica(settings, edge) as client:
        saved: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert saved.status_code == 200, saved.text
        await _wait_model(client, saved.json()["revision"], ("applied", "applied"))
        edge.offline.add("west.test")
        dropped: Final = await client.put(_MODEL, json={**_MODEL_BODY, "dataplanes": ["east"]})
        assert dropped.status_code == 200, dropped.text
        await _wait_model(client, dropped.json()["revision"], ("applied", "unreachable"))
        east_only: Final = {"Authorization": f"Bearer {codec.mint(east_admin)}"}
        status: Final = await client.get(f"{_MODEL}/status", headers=east_only)
        assert status.status_code == 200, status.text
        assert [target["dataplane_id"] for target in status.json()["dataplanes"]] == ["east"]
        refused: Final = await client.post(f"{_MODEL}/release", headers=east_only)
        assert refused.status_code == 403, refused.text
        released: Final = await client.post(f"{_MODEL}/release", headers=east_only, json={"dataplanes": ["east"]})
        assert released.status_code == 200, released.text
        assert released.json() == {"remaining": []}
        edge.offline.clear()
        pending: Final = await client.get(f"{_MODEL}/status")
        assert pending.status_code == 200, pending.text
        await _wait_model(client, pending.json()["revision"], ("deleted",))
        assert west not in edge.rows


@pytest.mark.asyncio
async def test_fleet_model_leaves_an_unrelated_generated_id_untouched(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    east: Final = ("east.test", "fleet-example")
    west: Final = ("west.test", "fleet-example")
    unrelated: Final = _RegionalDeployment(model_name="regional-only", litellm_params={"model": "openai/example"})
    edge: Final = _RegionalModels(rows={east: unrelated})
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        saved: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert saved.status_code == 200, saved.text
        status: Final = await _wait_model(client, saved.json()["revision"], ("error", "applied"))
        assert "already in use" in status["dataplanes"][0]["last_error"]
        assert edge.rows[east] == unrelated
        assert edge.create_attempts == [west]


@pytest.mark.asyncio
async def test_managed_model_reads_include_config_only_for_authorized_targets(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    settings: Final = _fleet_settings(services)
    policy: Final = build_policy({})
    assert isinstance(policy, RolePolicy)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(minutes=5), policy)
    viewer: Final = build_principal(
        policy, "east-viewer", None, frozenset({VIEWER_ROLE}), None, frozenset({"east"}), "session"
    )
    headers: Final = {"Authorization": f"Bearer {codec.mint(viewer)}"}
    async with _fleet_replica(settings, _RegionalModels(offline={"west.test"})) as client:
        defined: Final = await client.put(_MODEL, json=_MODEL_BODY)
        assert defined.status_code == 200, defined.text
        summary: Final = {**defined.json(), "dataplanes": ["east", "west"]}
        listing: Final = await client.get(f"{_MODELS}/managed")
        detail: Final = await client.get(f"{_MODEL}/desired")
        assert listing.status_code == 200, listing.text
        assert listing.json() == [summary]
        assert detail.status_code == 200, detail.text
        assert detail.json() == {
            **summary,
            "desired": {key: value for key, value in _MODEL_BODY.items() if key != "dataplanes"},
        }
        restricted: Final = await client.get(f"{_MODELS}/managed", headers=headers)
        hidden: Final = await client.get(f"{_MODEL}/desired", headers=headers)
        assert restricted.status_code == 200, restricted.text
        assert restricted.json() == []
        assert hidden.status_code == 404, hidden.text


@pytest.mark.asyncio
async def test_fleet_adopts_team_deployment_by_public_name_without_rewriting_it(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    model: Final = "team-chat"
    params: Final = {"model": "openai/gpt-4.1"}
    row: Final = _RegionalDeployment(
        model_name="model_name_team-a_deployment", litellm_params=params, team_id="team-a", team_public_model_name=model
    )
    edge: Final = _RegionalModels(rows={("east.test", "deployment"): row})
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        adopted: Final = await client.post(f"{_MODELS}/adopt", json={"model_name": model, "dataplanes": ["east"]})
        assert adopted.status_code == 200, adopted.text
        path: Final = f"{_MODELS}/{adopted.json()['fleet_model_id']}"
        defined: Final = await client.put(
            path, json={"model_name": model, "litellm_params": params, "dataplanes": ["east"]}
        )
        assert defined.status_code == 200, defined.text

        await _wait_model(client, defined.json()["revision"], ("applied",), path=path)
        assert edge.update_attempts == []
        assert edge.rows == {("east.test", "deployment"): row}


@pytest.mark.asyncio
async def test_model_adoption_requires_one_exact_deployment_per_target(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    row: Final = _RegionalDeployment(model_name="match", litellm_params={"model": "openai/gpt-4.1"})
    edge: Final = _RegionalModels(rows={("east.test", "one"): row, ("east.test", "two"): row})
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        body: Final = {"model_name": "match", "dataplanes": ["east", "west"]}
        rejected: Final = await client.post(f"{_MODELS}/adopt", json=body)
        assert rejected.status_code == 409, rejected.text
        assert [conflict["dataplane_id"] for conflict in rejected.json()["conflicts"]] == ["east", "west"]
        edge.rows.pop(("east.test", "two"))
        edge.rows[("west.test", "three")] = row
        accepted: Final = await client.post(f"{_MODELS}/adopt", json=body)
        assert accepted.status_code == 200, accepted.text
        path: Final = f"{_MODELS}/{accepted.json()['fleet_model_id']}"
        defined: Final = await client.put(path, json=_MODEL_BODY)
        assert defined.status_code == 200, defined.text
        await eventually(lambda: edge.rows[("east.test", "one")].model_name == _MODEL_BODY["model_name"])
        status: Final = await client.get(f"{path}/status")
        assert [target["model_id"] for target in status.json()["dataplanes"]] == ["one", "three"]
        assert edge.create_attempts == []

        reduced: Final = await client.put(path, json={**_MODEL_BODY, "dataplanes": ["east"], "rpm": 25})
        assert reduced.status_code == 200, reduced.text
        removed: Final = await _wait_model(client, reduced.json()["revision"], ("applied", "deleted"), path=path)
        assert [target["model_id"] for target in removed["dataplanes"]] == ["one", "three"]
        assert edge.rows[("east.test", "one")].litellm_params.get("rpm") == 25
        assert ("west.test", "three") not in edge.rows
        assert edge.create_attempts == []


@dataclass
class _RegionalKeys:
    keys: dict[tuple[str, str], tuple[str, RegionalFleetKey]]
    offline: set[str] = field(default_factory=set)
    writes: list[tuple[str, str, dict[str, object]]] = field(default_factory=list)
    read_timeouts: set[str] = field(default_factory=set)
    slow_read_started: asyncio.Event | None = None
    release_read: asyncio.Event = field(default_factory=asyncio.Event)
    deletes: list[tuple[str, str]] = field(default_factory=list)

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        params: Sequence[tuple[str, str]] | None = None,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float,
    ) -> AsyncIterator[httpx.Response]:
        request: Final = httpx.Request(method, url, params=params, headers=headers)
        host: Final = request.url.host
        assert request.headers["Authorization"] == f"Bearer sk-{host.removesuffix('.test')}"
        if host in self.offline:
            raise httpx.ConnectError("proxy stopped", request=request)
        alias: Final = request.url.params.get("key_alias")
        key_id: Final = request.url.params.get("key_id")
        if request.url.path == "/key/fleet/info":
            assert method == "GET"
            if key_id is not None and self.slow_read_started is not None:
                self.slow_read_started.set()
                await self.release_read.wait()
            if host in self.read_timeouts:
                await asyncio.sleep(timeout)
                raise httpx.ReadTimeout("proxy paused", request=request)
            hits: Final = tuple(
                row
                for (region, identifier), (name, row) in self.keys.items()
                if region == host and (name == alias if alias is not None else identifier == key_id)
            )
            if len(hits) != 1:
                yield httpx.Response(404 if not hits else 409, json={"token": "regional-secret-hash"}, request=request)
            else:
                yield httpx.Response(200, json=hits[0].model_dump(mode="json"), request=request)
            return
        if request.url.path == "/key/fleet/delete":
            assert method == "POST" and json is not None and json.keys() == {"key_id"}
            self.deletes.append((host, str(json["key_id"])))
            self.keys.pop((host, str(json["key_id"])), None)
            yield httpx.Response(204, request=request)
            return
        assert method == "POST" and request.url.path == "/key/update"
        assert json is not None and json.keys() <= {"fleet_key_id", "tpm_limit", "rpm_limit", "models", "max_budget"}
        updating: Final = UpdateKeyRequest.model_validate(json).fleet_key_id
        assert updating is not None
        limits: Final = {key: value for key, value in json.items() if key != "fleet_key_id"}
        name, before = self.keys[host, updating]
        self.writes.append((host, updating, limits))
        self.keys[host, updating] = (
            name,
            RegionalFleetKey.model_validate({**before.model_dump(mode="json"), **limits}),
        )
        yield httpx.Response(204, request=request)


async def _wait_fleet_key(
    client: httpx.AsyncClient, path: str, revision: str, states: tuple[str, ...]
) -> FleetKeyStatus:
    async with asyncio.timeout(20):
        while True:
            response: Final = await client.get(f"{path}/status")
            assert response.status_code == 200, response.text
            assert "regional-secret-hash" not in response.text
            snapshot: Final = FleetKeyStatus.model_validate(response.json())
            if snapshot.revision == revision and tuple(target.state for target in snapshot.dataplanes) == states:
                return snapshot
            await asyncio.sleep(0.025)


@pytest.mark.asyncio
async def test_fleet_key_revision_precondition_preserves_new_limits_and_is_optional(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    east: Final = ("east.test", "east-id")
    west: Final = ("west.test", "west-id")
    edge: Final = _RegionalKeys(
        {
            east: ("finance", RegionalFleetKey(key_id=east[1])),
            west: ("finance", RegionalFleetKey(key_id=west[1])),
        }
    )
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        adopted: Final = (
            (
                await client.post(
                    "/api/v1/fleet/keys/adopt", json={"key_alias": "finance", "dataplanes": ["east", "west"]}
                )
            )
            .raise_for_status()
            .json()
        )
        path: Final = f"/api/v1/fleet/keys/{adopted['fleet_key_id']}"
        updated: Final = await client.put(
            path, json={"dataplanes": ["east", "west"], "rpm_limit": 42, "expected_revision": adopted["revision"]}
        )
        assert updated.status_code == 200, updated.text
        await _wait_fleet_key(client, path, updated.json()["revision"], ("applied", "applied"))

        stale_payload: Final = {"dataplanes": ["east"], "rpm_limit": 24}
        stale: Final = await client.put(path, json={**stale_payload, "expected_revision": adopted["revision"]})
        assert stale.status_code == 409, stale.text
        assert stale.headers["content-type"] == "application/problem+json"
        assert stale.json()["type"] == "urn:litellm:error:fleet-revision-conflict"
        unchanged: Final = (await client.get(f"{path}/desired")).raise_for_status().json()
        assert unchanged["revision"] == updated.json()["revision"]
        assert unchanged["dataplanes"] == ["east", "west"]
        assert {key: row.rpm_limit for key, (_, row) in edge.keys.items()} == {east: 42, west: 42}

        legacy: Final = await client.put(path, json=stale_payload)
        assert legacy.status_code == 200, legacy.text
        await _wait_fleet_key(client, path, legacy.json()["revision"], ("applied", "deleted"))


@pytest.mark.asyncio
async def test_fleet_key_release_invalidates_open_edit_without_deleting_the_regional_key(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalKeys(
        {
            ("east.test", "east-id"): ("finance", RegionalFleetKey(key_id="east-id")),
            ("west.test", "west-id"): ("finance", RegionalFleetKey(key_id="west-id")),
        }
    )
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        adopted: Final = (
            (
                await client.post(
                    "/api/v1/fleet/keys/adopt", json={"key_alias": "finance", "dataplanes": ["east", "west"]}
                )
            )
            .raise_for_status()
            .json()
        )
        path: Final = f"/api/v1/fleet/keys/{adopted['fleet_key_id']}"
        opened: Final = (await client.get(f"{path}/desired")).raise_for_status().json()
        released: Final = await client.post(f"{path}/release", json={"dataplanes": ["west"]})
        assert released.status_code == 200, released.text
        assert released.json() == {"remaining": ["east"]}
        stale: Final = await client.put(
            path, json={"dataplanes": ["east"], "rpm_limit": 24, "expected_revision": opened["revision"]}
        )
        assert stale.status_code == 409, stale.text
        assert stale.json()["type"] == "urn:litellm:error:fleet-revision-conflict"
        reloaded: Final = (await client.get(f"{path}/desired")).raise_for_status().json()
        fresh: Final = await client.put(
            path, json={"dataplanes": ["east"], "rpm_limit": 24, "expected_revision": reloaded["revision"]}
        )
        assert fresh.status_code == 200, fresh.text
        await _wait_fleet_key(client, path, fresh.json()["revision"], ("applied",))
        assert {key: row.rpm_limit for key, (_, row) in edge.keys.items()} == {
            ("east.test", "east-id"): 24,
            ("west.test", "west-id"): None,
        }
        forgotten: Final = await client.post(f"{path}/release")
        assert forgotten.status_code == 200, forgotten.text
        missing: Final = await client.put(
            path, json={"dataplanes": ["east"], "rpm_limit": 30, "expected_revision": fresh.json()["revision"]}
        )
        assert missing.status_code == 404, missing.text


@pytest.mark.asyncio
async def test_fleet_key_put_can_supersede_revision_during_regional_read(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    key: Final = RegionalFleetKey(key_id="east-id")
    read_started: Final = asyncio.Event()
    edge: Final = _RegionalKeys({("east.test", key.key_id): ("fleet-proof", key)}, slow_read_started=read_started)
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        adopted: Final = await client.post(
            "/api/v1/fleet/keys/adopt", json={"key_alias": "fleet-proof", "dataplanes": ["east"]}
        )
        assert adopted.status_code == 200, adopted.text
        path: Final = f"/api/v1/fleet/keys/{adopted.json()['fleet_key_id']}"
        payload: Final = {"dataplanes": ["east"], "rpm_limit": 42}
        initial: Final = await client.put(path, json=payload)
        assert initial.status_code == 200, initial.text
        await asyncio.wait_for(read_started.wait(), timeout=10)
        try:
            async with asyncio.timeout(5):
                latest: Final = await client.put(path, json={**payload, "rpm_limit": 84})
            assert latest.status_code == 200, latest.text
            assert latest.json()["revision"] != initial.json()["revision"]
            assert edge.writes == []
        finally:
            edge.release_read.set()
        await _wait_fleet_key(client, path, latest.json()["revision"], ("applied",))
        assert edge.writes == [("east.test", key.key_id, {"rpm_limit": 84})]


@pytest.mark.asyncio
async def test_fleet_key_readoption_repairs_only_the_same_regional_key(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalKeys(
        {
            ("east.test", "east-id"): ("finance", RegionalFleetKey(key_id="east-id")),
            ("west.test", "west-id"): ("finance", RegionalFleetKey(key_id="west-id")),
            ("new-west.test", "other-id"): ("finance", RegionalFleetKey(key_id="other-id")),
        }
    )
    settings: Final = _fleet_settings(services).model_copy(update={"dataplanes": {}})
    async with _fleet_replica(settings, edge) as client:
        for region in ("east", "west"):
            registered: Final = await client.put(
                f"/api/v1/dataplanes/{region}",
                json={"url": f"https://{region}.test", "service_token": {"token": f"sk-{region}"}},
            )
            assert registered.status_code == 200, registered.text
        adopted: Final = await client.post(
            "/api/v1/fleet/keys/adopt", json={"key_alias": "finance", "dataplanes": ["east", "west"]}
        )
        assert adopted.status_code == 200, adopted.text
        key_id: Final = adopted.json()["fleet_key_id"]
        path: Final = f"/api/v1/fleet/keys/{key_id}"
        saved: Final = await client.put(path, json={"dataplanes": ["east", "west"], "rpm_limit": 42})
        assert saved.status_code == 200, saved.text
        revision: Final = saved.json()["revision"]
        await _wait_fleet_key(client, path, revision, ("applied", "applied"))
        new_region: Final = "new-west"
        moved: Final = await client.put(
            "/api/v1/dataplanes/west",
            json={"url": f"https://{new_region}.test", "service_token": {"token": f"sk-{new_region}"}},
        )
        assert moved.status_code == 200, moved.text
        await _wait_fleet_key(client, path, revision, ("applied", "unreachable"))

        payload: Final = {"fleet_key_id": key_id, "key_alias": "finance", "dataplanes": ["west"]}
        refused: Final = await client.post("/api/v1/fleet/keys/adopt", json=payload)
        assert refused.status_code == 409, refused.text
        assert refused.json()["conflicts"] == [{"dataplane_id": "west", "reason": "Existing key link does not match."}]
        assert sorted(host for host, _, _ in edge.writes) == ["east.test", "west.test"]
        del edge.keys[("new-west.test", "other-id")]
        edge.keys[("new-west.test", "west-id")] = ("finance", RegionalFleetKey(key_id="west-id"))
        repaired: Final = await client.post("/api/v1/fleet/keys/adopt", json=payload)
        assert repaired.status_code == 200, repaired.text
        assert repaired.json() == saved.json()
        await _wait_fleet_key(client, path, revision, ("applied", "applied"))
        repeated: Final = await client.post("/api/v1/fleet/keys/adopt", json=payload)
        assert repeated.status_code == 200, repeated.text
        assert repeated.json() == repaired.json()
        assert sorted(host for host, _, _ in edge.writes) == ["east.test", "new-west.test", "west.test"]
        assert edge.keys[("new-west.test", "west-id")][1].rpm_limit == 42


@pytest.mark.asyncio
async def test_fleet_key_resumes_at_new_registered_url_without_readoption(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    key: Final = RegionalFleetKey(key_id="west-id")
    edge: Final = _RegionalKeys({("west.test", key.key_id): ("fleet-proof", key)})
    settings: Final = _fleet_settings(services).model_copy(update={"dataplanes": {}})
    async with _fleet_replica(settings, edge) as client:
        region: Final = "west"
        registered: Final = await client.put(
            f"/api/v1/dataplanes/{region}",
            json={"url": f"https://{region}.test", "service_token": {"token": f"sk-{region}"}},
        )
        assert registered.status_code == 200, registered.text
        adopted: Final = await client.post(
            "/api/v1/fleet/keys/adopt", json={"key_alias": "fleet-proof", "dataplanes": ["west"]}
        )
        assert adopted.status_code == 200, adopted.text
        path: Final = f"/api/v1/fleet/keys/{adopted.json()['fleet_key_id']}"
        saved: Final = await client.put(path, json={"dataplanes": ["west"], "rpm_limit": 42})
        assert saved.status_code == 200, saved.text
        await _wait_fleet_key(client, path, saved.json()["revision"], ("applied",))

        new_region: Final = "new-west"
        destination: Final = (f"{new_region}.test", key.key_id)
        edge.keys[destination] = edge.keys.pop(("west.test", key.key_id))
        moved: Final = await client.put(
            "/api/v1/dataplanes/west",
            json={"url": f"https://{destination[0]}", "service_token": {"token": f"sk-{new_region}"}},
        )
        assert moved.status_code == 200, moved.text
        edited: Final = await client.put(path, json={"dataplanes": ["west"], "rpm_limit": 84})
        assert edited.status_code == 200, edited.text
        await _wait_fleet_key(client, path, edited.json()["revision"], ("applied",))
        assert edge.keys[destination][1].rpm_limit == 84
        assert edge.writes == [("west.test", key.key_id, {"rpm_limit": 42}), (*destination, {"rpm_limit": 84})]


@pytest.mark.asyncio
async def test_fleet_key_status_returns_unreachable_without_retrying_applied_target(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalKeys(
        {
            ("east.test", "east-id"): ("finance", RegionalFleetKey(key_id="east-id", rpm_limit=42)),
            ("west.test", "west-id"): ("finance", RegionalFleetKey(key_id="west-id", rpm_limit=42)),
        }
    )
    settings: Final = _fleet_settings(services).model_copy(
        update={"dataplane_timeout_seconds": 0.5, "dataplane_retry_attempts": 3}
    )
    async with _fleet_replica(settings, edge) as client:
        adopted: Final = await client.post(
            "/api/v1/fleet/keys/adopt", json={"key_alias": "finance", "dataplanes": ["east", "west"]}
        )
        assert adopted.status_code == 200, adopted.text
        path: Final = f"/api/v1/fleet/keys/{adopted.json()['fleet_key_id']}"
        saved: Final = await client.put(path, json={"dataplanes": ["east", "west"], "rpm_limit": 42})
        assert saved.status_code == 200, saved.text
        revision: Final = saved.json()["revision"]
        await _wait_fleet_key(client, path, revision, ("applied", "applied"))

        edge.read_timeouts.add("west.test")
        async with asyncio.timeout(1.4):
            response: Final = await client.get(f"{path}/status")
        assert response.status_code == 200, response.text
        status: Final = FleetKeyStatus.model_validate(response.json())
        east, west = status.dataplanes
        assert (east.dataplane_id, east.state, east.last_error) == ("east", "applied", None)
        assert (west.dataplane_id, west.state, west.last_error) == (
            "west",
            "unreachable",
            "Dataplane could not be reached.",
        )
        assert west.applied_revision == west.attempted_revision == revision


@pytest.mark.asyncio
async def test_fleet_keys_adopt_exact_aliases_then_reconcile_only_managed_fields(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    east: Final = ("east.test", "east-id")
    west: Final = ("west.test", "west-id")
    duplicate: Final = ("east.test", "duplicate")
    edge: Final = _RegionalKeys(
        {
            east: ("finance", RegionalFleetKey(key_id=east[1], models=("regional",), max_budget=15)),
            duplicate: ("finance", RegionalFleetKey(key_id=duplicate[1])),
            west: ("FINANCE", RegionalFleetKey(key_id=west[1], max_budget=20)),
        }
    )
    settings: Final = _fleet_settings(services)
    policy: Final = build_policy({})
    assert isinstance(policy, RolePolicy)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(minutes=5), policy)
    viewer: Final = build_principal(
        policy, "east-viewer", None, frozenset({VIEWER_ROLE}), None, frozenset({"east"}), "session"
    )
    headers: Final = {"Authorization": f"Bearer {codec.mint(viewer)}"}
    async with _fleet_replica(settings, edge) as client:
        adoption: Final = {"key_alias": "finance", "dataplanes": ["east", "west"]}
        conflicts: Final = await client.post("/api/v1/fleet/keys/adopt", json=adoption)
        assert conflicts.status_code == 409, conflicts.text
        assert conflicts.json()["conflicts"] == [
            {"dataplane_id": "east", "reason": "The alias is ambiguous or the regional key has no stable ID."},
            {"dataplane_id": "west", "reason": "No matching regional key."},
        ]
        assert "regional-secret-hash" not in conflicts.text
        del edge.keys[duplicate]
        edge.keys[west] = ("finance", edge.keys[west][1])
        adopted: Final = await client.post("/api/v1/fleet/keys/adopt", json=adoption)
        assert adopted.status_code == 200, adopted.text
        path: Final = f"/api/v1/fleet/keys/{adopted.json()['fleet_key_id']}"
        restricted: Final = await client.get("/api/v1/fleet/keys", headers=headers)
        hidden: Final = await client.get(f"{path}/desired", headers=headers)
        assert restricted.status_code == 200, restricted.text
        assert restricted.json() == []
        assert hidden.status_code == 404, hidden.text
        await _wait_fleet_key(client, path, adopted.json()["revision"], ("pending", "pending"))
        assert edge.writes == []

        edge.offline.add(west[0])
        desired: Final = {"dataplanes": ["east", "west"], "rpm_limit": 42, "tpm_limit": 0, "models": ["chat"]}
        saved: Final = await client.put(path, json=desired)
        assert saved.status_code == 200, saved.text
        revision: Final = saved.json()["revision"]
        status: Final = await _wait_fleet_key(client, path, revision, ("applied", "unreachable"))
        assert status.dataplanes[1].attempted_revision == revision
        assert status.dataplanes[1].applied_revision is None
        assert edge.writes == [(east[0], east[1], {"models": ["chat"], "rpm_limit": 42, "tpm_limit": 0})]
        edge.offline.clear()
        await _wait_fleet_key(client, path, revision, ("applied", "applied"))
        assert edge.keys[west][1] == RegionalFleetKey(
            key_id=west[1], models=("chat",), rpm_limit=42, tpm_limit=0, max_budget=20
        )

        edge.keys[east] = ("renamed", edge.keys[east][1].model_copy(update={"rpm_limit": 9, "max_budget": 17}))
        edge.keys[duplicate] = ("finance", RegionalFleetKey(key_id=duplicate[1], rpm_limit=5))
        await _wait_fleet_key(client, path, revision, ("drifted", "applied"))
        await _wait_fleet_key(client, path, revision, ("applied", "applied"))
        assert edge.writes[-1] == (east[0], east[1], {"rpm_limit": 42})
        assert edge.keys[east][1].max_budget == 17
        assert edge.keys[duplicate][1].rpm_limit == 5

        changed: Final = await client.put(
            path, json={"dataplanes": ["east"], "max_budget": 0, "models": [], "rpm_limit": None}
        )
        assert changed.status_code == 200, changed.text
        summary: Final = {**changed.json(), "dataplanes": ["east"]}
        listing: Final = await client.get("/api/v1/fleet/keys", headers=headers)
        detail: Final = await client.get(f"{path}/desired", headers=headers)
        assert listing.status_code == 200, listing.text
        assert listing.json() == [summary]
        assert detail.status_code == 200, detail.text
        assert detail.json() == {
            **summary,
            "adopted_dataplanes": ["east"],
            "desired": {"max_budget": 0, "models": [], "rpm_limit": None},
        }
        await _wait_fleet_key(client, path, changed.json()["revision"], ("applied", "deleted"))
        assert edge.keys[east][1] == RegionalFleetKey(key_id=east[1], models=(), tpm_limit=0, max_budget=0)
        assert west not in edge.keys
        restored: Final = await client.put(path, json={"dataplanes": ["east", "west"], "rpm_limit": 31})
        assert restored.status_code == 409, restored.text
        assert restored.json()["conflicts"] == [
            {
                "dataplane_id": "west",
                "reason": "The regional key was deleted. Release this dataplane and adopt it again.",
            }
        ]
        audit: Final = await client.get("/api/v1/audit")
        assert audit.status_code == 200, audit.text
        assert all(marker not in audit.text for marker in ("regional-secret-hash", "east-id", "west-id"))
        assert "/key/update" in audit.text


@pytest.mark.asyncio
async def test_deleting_a_dataplane_forgets_its_fleet_targets_and_fleet_delete_spares_that_region(
    services: Services,
) -> None:
    await asyncio.to_thread(migrate, services.url)
    east: Final = ("east.test", "east-id")
    west: Final = ("west.test", "west-id")
    edge: Final = _RegionalKeys(
        {east: ("finance", RegionalFleetKey(key_id=east[1])), west: ("finance", RegionalFleetKey(key_id=west[1]))}
    )
    settings: Final = _fleet_settings(services).model_copy(update={"dataplanes": {}})
    async with _fleet_replica(settings, edge) as client:
        for region in ("east", "west"):
            registered: Final = await client.put(
                f"/api/v1/dataplanes/{region}",
                json={"url": f"https://{region}.test", "service_token": {"token": f"sk-{region}"}},
            )
            assert registered.status_code == 200, registered.text
        adopted: Final = await client.post(
            "/api/v1/fleet/keys/adopt", json={"key_alias": "finance", "dataplanes": ["east", "west"]}
        )
        assert adopted.status_code == 200, adopted.text
        path: Final = f"/api/v1/fleet/keys/{adopted.json()['fleet_key_id']}"
        saved: Final = await client.put(path, json={"dataplanes": ["east", "west"], "rpm_limit": 42})
        assert saved.status_code == 200, saved.text
        await _wait_fleet_key(client, path, saved.json()["revision"], ("applied", "applied"))
        removed: Final = await client.delete("/api/v1/dataplanes/west")
        assert removed.status_code == 204, removed.text
        remaining: Final = await _wait_fleet_key(client, path, saved.json()["revision"], ("applied",))
        assert [target.dataplane_id for target in remaining.dataplanes] == ["east"]
        deleting: Final = await client.delete(path)
        assert deleting.status_code == 202, deleting.text
        await _wait_fleet_key(client, path, deleting.json()["revision"], ("deleted",))
        assert edge.deletes == [east]
        assert set(edge.keys) == {west}
        retired: Final = await client.delete("/api/v1/dataplanes/east")
        assert retired.status_code == 204, retired.text
        forgotten: Final = await client.get(f"{path}/status")
        assert forgotten.status_code == 404, forgotten.text


@pytest.mark.asyncio
async def test_fleet_budget_quarantines_bad_committed_rows(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    settings: Final = _fleet_settings(services).model_copy(
        update={"dataplanes": {"east": _fleet_settings(services).dataplanes["east"]}}
    )
    policy: Final = build_policy({"budget-editor": RoleDefinition(frozenset({Scope.FLEET_WRITE}), frozenset())})
    assert isinstance(policy, RolePolicy)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(minutes=5), policy)
    editor: Final = build_principal(
        policy, "editor", None, frozenset({"budget-editor", VIEWER_ROLE}), None, frozenset(), "session"
    )
    headers: Final = {"Authorization": f"Bearer {codec.mint(editor)}"}
    store: Final = PostgresStore.build(services.url)
    try:
        async with _fleet_replica(settings, edge) as client:
            registered: Final = await client.put(
                "/api/v1/dataplanes/west",
                json={"url": "https://west.test", "service_token": {"token": "sk-west"}},
            )
            assert registered.status_code == 200, registered.text
            role: Final = await client.put("/api/v1/roles/budget-editor", json={"scopes": ["fleet:write"]})
            assert role.status_code == 200, role.text
            path: Final = await _adopt(client)
            async with store.transaction() as transaction:
                await transaction.write(
                    Entry(
                        revision="1-0",
                        change=Change(
                            op="upsert",
                            kind="role",
                            name="budget-editor",
                            actor="test",
                            entity={"scopes": ["fleet:write", "invalid:scope"]},
                        ),
                    )
                )
                await transaction.write(
                    Entry(
                        revision="2-0",
                        change=Change(
                            op="upsert",
                            kind="dataplane",
                            name="west",
                            actor="test",
                            entity={"url": "https://west.test", "service_token": {}},
                        ),
                    )
                )
            changed: Final = await _put(client, path, 25)
            denied: Final = await client.put(path, json={"max_budget": 90}, headers=headers)
            assert denied.status_code == 403, denied.text
            status: Final = await _wait_status(client, path, changed.revision, ("applied", "unreachable"))
            assert status.dataplanes[1].applied_revision is None
            assert status.dataplanes[1].last_error == "Dataplane is missing or its registered URL changed."
            assert edge.writes == [("east.test", {"team_id": "east-team", "max_budget": 25})]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_fleet_team_readoption_repairs_only_the_same_regional_team(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams(team_ids={"new-west.test": "different-team"})
    edge.budgets["new-west.test"] = _RegionalBudget()
    settings: Final = _fleet_settings(services).model_copy(update={"dataplanes": {}})
    async with _fleet_replica(settings, edge) as client:
        for region in ("east", "west"):
            registered: Final = await client.put(
                f"/api/v1/dataplanes/{region}",
                json={"url": f"https://{region}.test", "service_token": {"token": f"sk-{region}"}},
            )
            assert registered.status_code == 200, registered.text
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 25)
        await _wait_status(client, path, changed.revision, ("applied", "applied"))
        moved: Final = await client.put(
            "/api/v1/dataplanes/west",
            json={"url": "https://new-west.test", "service_token": {"token": "sk-west"}},
        )
        assert moved.status_code == 200, moved.text
        blocked: Final = await _wait_status(client, path, changed.revision, ("applied", "unreachable"))
        assert blocked.dataplanes[1].last_error == "Dataplane is missing or its registered URL changed."
        payload: Final = {"team_alias": "engineering", "dataplanes": ["west"], "fleet_team_id": changed.fleet_team_id}
        refused: Final = await client.post(f"{_FLEET}/adopt", json=payload)
        assert refused.status_code == 409, refused.text
        assert refused.json()["conflicts"] == [{"dataplane_id": "west", "reason": "Existing team link does not match."}]
        assert sorted(host for host, _ in edge.writes) == ["east.test", "west.test"]
        edge.team_ids.clear()
        repaired: Final = await client.post(f"{_FLEET}/adopt", json=payload)
        assert repaired.status_code == 200, repaired.text
        assert ManagedFleetTeam.model_validate(repaired.json()) == changed
        await _wait_status(client, path, changed.revision, ("applied", "applied"))
        repeated: Final = await client.post(f"{_FLEET}/adopt", json=payload)
        assert repeated.status_code == 200, repeated.text
        assert repeated.json() == repaired.json()
        assert sorted(host for host, _ in edge.writes) == ["east.test", "new-west.test", "west.test"]
        assert edge.budgets["new-west.test"].max_budget == 25


@pytest.mark.asyncio
@pytest.mark.parametrize("already_applied", [False, True])
@pytest.mark.parametrize(
    ("status_code", "body", "reason"),
    [
        (403, {}, "HTTP 403 with the service_token credential"),
        (404, {}, "HTTP 404 with the service_token credential"),
        (302, {"team_info": {"max_budget": 25, "budget_duration": "7d"}}, "HTTP 302 with the service_token credential"),
        (200, {}, "unexpected response shape: 1 validation error(s)"),
    ],
)
async def test_fleet_status_reports_regional_read_failures_as_pending(
    services: Services, status_code: int, body: dict[str, object], reason: str, already_applied: bool
) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams(read_failures={} if already_applied else {"west.test": (status_code, body)})
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 25)
        if already_applied:
            await _wait_status(client, path, changed.revision, ("applied", "applied"))
            edge.read_failures["west.test"] = (status_code, body)
        async with asyncio.timeout(10):
            while True:
                reply = await client.get(f"{path}/status")  # rebind-ok: poll for the regional read failure
                assert reply.status_code == 200, reply.text
                west = FleetTeamStatus.model_validate(reply.json()).dataplanes[1]  # rebind-ok: refresh west status
                if west.last_error is not None:
                    break
                await asyncio.sleep(0.025)
        assert west.dataplane_id == "west"
        assert west.desired_revision == changed.revision
        assert west.applied_revision == (changed.revision if already_applied else None)
        assert (west.state, west.last_error) == ("pending", reason)
        assert sum(host == "west.test" for host, _ in edge.writes) == int(already_applied)
        if not already_applied:
            audit: Final = await client.get("/api/v1/audit", params={"dataplane": "west"})
            assert audit.status_code == 200, audit.text
            assert {item["decision"] for item in audit.json()["items"] if (item["detail"] or "").endswith(reason)} == {
                "denied"
            }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "state", "reason"),
    [
        (httpx.ConnectError, "unreachable", "unreachable after 1 attempt(s): ConnectError"),
        (httpx.ReadTimeout, "unreachable", "unreachable after 1 attempt(s): ReadTimeout"),
        (403, "pending", "Dataplane budget update failed (HTTP 403)."),
    ],
)
async def test_fleet_status_distinguishes_regional_write_transport_and_http_failures(
    services: Services, failure: int | type[httpx.HTTPError], state: str, reason: str
) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams(write_failures={"west.test": failure})
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 25)
        async with asyncio.timeout(10):
            while True:
                reply = await client.get(f"{path}/status")  # rebind-ok: poll for the regional write failure
                assert reply.status_code == 200, reply.text
                west = FleetTeamStatus.model_validate(reply.json()).dataplanes[1]  # rebind-ok: refresh west status
                if west.last_error is not None:
                    break
                await asyncio.sleep(0.025)
        assert west.dataplane_id == "west"
        assert west.desired_revision == changed.revision
        assert west.applied_revision is None
        assert (west.state, west.last_error) == (state, reason)


@pytest.mark.asyncio
async def test_concurrent_fleet_team_puts_converge_to_the_last_committed_stream_revision(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    settings: Final = _fleet_settings(services)
    async with _fleet_replica(settings, edge) as first, _fleet_replica(settings, edge) as second:
        path: Final = await _adopt(first)
        earlier, later = sorted(
            await asyncio.gather(_put(first, path, 25), _put(second, path, 50)),
            key=lambda response: revision_key(response.revision),
        )
        status: Final = await _wait_status(first, path, later.revision, ("applied", "applied"))
        assert earlier.revision != later.revision
        assert status.desired == later.desired
        assert tuple(target.applied_revision for target in status.dataplanes) == (later.revision, later.revision)
        assert later.desired is not None
        assert edge.budgets == {
            "east.test": _RegionalBudget(max_budget=later.desired.max_budget),
            "west.test": _RegionalBudget(max_budget=later.desired.max_budget),
        }


def _tracked_fleet_settings(services: Services) -> tuple[ControlPlaneSettings, str]:
    app_name: Final = f"fleet_put_{uuid4().hex}"
    app_url: Final = make_url(database_url(services.url)).update_query_dict({"application_name": app_name})
    settings: Final = _fleet_settings(services).model_copy(
        update={"database_url": SecretStr(app_url.render_as_string(hide_password=False))}
    )
    return settings, app_name


async def _wait_for_put_row_lock(services: Services, app_name: str, put: asyncio.Task[ManagedFleetTeam]) -> None:
    engine: Final = engine_for(services.url)
    try:
        async with engine.connect() as probe, asyncio.timeout(10):
            while not put.done():
                waiting = await probe.scalar(  # rebind-ok: poll for the PUT row lock
                    text(
                        "SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE application_name = :app "
                        "AND wait_event_type = 'Lock' AND (query LIKE 'UPDATE control_plane_fleet_teams SET%' "
                        "OR query LIKE '%FROM control_plane_fleet_teams%FOR UPDATE'))"
                    ),
                    {"app": app_name},
                )
                await probe.commit()
                if waiting:
                    return
                await asyncio.sleep(0.025)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_fleet_team_put_can_supersede_revision_during_regional_compare(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams(slow_read="east.test")
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        path: Final = await _adopt(client)
        initial: Final = await _put(client, path, 25)
        await asyncio.wait_for(edge.slow_read_started.wait(), timeout=10)
        try:
            async with asyncio.timeout(5):
                latest: Final = await _put(client, path, 50)
            assert latest.revision != initial.revision
        finally:
            edge.release_read.set()
        await _wait_status(client, path, latest.revision, ("applied", "applied"))
        assert [body for host, body in edge.writes if host == "east.test"] == [
            {"team_id": "east-team", "max_budget": 50}
        ]


@pytest.mark.asyncio
async def test_fleet_team_put_waits_for_inflight_regional_write(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    settings, app_name = _tracked_fleet_settings(services)
    edge: Final = _RegionalTeams(slow_write="east.test")
    async with _fleet_replica(settings, edge) as client:
        path: Final = await _adopt(client)
        await _put(client, path, 25)
        await asyncio.wait_for(edge.slow_write_started.wait(), timeout=10)
        later: Final = asyncio.create_task(_put(client, path, 50))
        try:
            await _wait_for_put_row_lock(services, app_name, later)
            put_committed_before_release: Final = later.done()
            assert edge.budgets["east.test"].max_budget is None
        finally:
            edge.release_write.set()
            latest: Final = await asyncio.wait_for(later, timeout=10)

        await _wait_status(client, path, latest.revision, ("applied", "applied"))
        east_budgets: Final = [body["max_budget"] for host, body in edge.writes if host == "east.test"]
        assert east_budgets == [25, 50]
        assert not put_committed_before_release, f"PUT committed before east received stale budget {east_budgets[0]}"


@pytest.mark.asyncio
async def test_waiting_fleet_team_put_does_not_block_status_or_config_writes(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    settings, app_name = _tracked_fleet_settings(services)
    edge: Final = _RegionalTeams(slow_write="east.test")
    async with _fleet_replica(settings, edge) as client:
        path: Final = await _adopt(client)
        initial: Final = await _put(client, path, 25)
        await asyncio.wait_for(edge.slow_write_started.wait(), timeout=10)
        later: Final = asyncio.create_task(_put(client, path, 50))
        try:
            await _wait_for_put_row_lock(services, app_name, later)
            assert not later.done()
            status, role = await asyncio.wait_for(
                asyncio.gather(
                    client.get(f"{path}/status"),
                    client.put("/api/v1/roles/unrelated-reader", json={"scopes": ["usage:read"]}),
                ),
                timeout=5,
            )
            assert status.status_code == 200, status.text
            assert FleetTeamStatus.model_validate(status.json()).revision == initial.revision
            assert role.status_code == 200, role.text
            assert not later.done()
        finally:
            edge.release_write.set()
            latest: Final = await asyncio.wait_for(later, timeout=10)
        await _wait_status(client, path, latest.revision, ("applied", "applied"))


@pytest.mark.asyncio
async def test_fleet_worker_retries_and_logs_unexpected_store_errors(
    services: Services, caplog: pytest.LogCaptureFixture
) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    container: Final = build_container(_fleet_settings(services), transport=edge)
    store: Final = container.runtime_config.store
    assert isinstance(store, PostgresStore)
    faults: Final = {
        "SELECT control_plane_fleet_team_dataplanes.fleet_team_id,": "pending query failed once",
        "FOR UPDATE OF control_plane_fleet_team_dataplanes SKIP LOCKED": "mapping claim failed once",
    }

    @event.listens_for(store.engine.sync_engine, "before_cursor_execute")
    def fail_once(_connection: object, _cursor: object, statement: str, *_args: object) -> None:
        match: Final = next((fragment for fragment in faults if fragment in statement), None)
        if match is not None:
            raise RuntimeError(faults.pop(match))

    app: Final = create_app(container, Licensed())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control",
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
        ) as client,
    ):
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 45)
        await _wait_status(client, path, changed.revision, ("applied", "applied"))
        assert sorted(edge.writes, key=lambda write: write[0]) == [
            ("east.test", {"team_id": "east-team", "max_budget": 45}),
            ("west.test", {"team_id": "west-team", "max_budget": 45}),
        ]
        assert [
            str(record.exc_info[1])
            for record in caplog.records
            if record.name == "litellm.control_plane.fleet" and record.exc_info
        ] == ["pending query failed once", "mapping claim failed once"]


@pytest.mark.asyncio
async def test_fleet_worker_applies_healthy_mapping_while_another_read_is_blocked(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams(slow_read="east.test")
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 10)
        async with asyncio.timeout(10):
            await edge.slow_read_started.wait()
            partial: Final = await _wait_status(client, path, changed.revision, ("pending", "applied"))
        assert tuple(target.applied_revision for target in partial.dataplanes) == (None, changed.revision)
        assert edge.writes == [("west.test", {"team_id": "west-team", "max_budget": 10})]
        edge.release_read.set()
        await _wait_status(client, path, changed.revision, ("applied", "applied"))


@pytest.mark.asyncio
async def test_fleet_status_reads_healthy_mapping_while_another_read_is_blocked(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams()
    async with _fleet_replica(_fleet_settings(services), edge) as client:
        path: Final = await _adopt(client)
        changed: Final = await _put(client, path, 10)
        await _wait_status(client, path, changed.revision, ("applied", "applied"))

        edge.slow_read = "east.test"
        edge.west_read_started.clear()
        pending: Final = asyncio.create_task(client.get(f"{path}/status"))
        try:
            async with asyncio.timeout(10):
                await edge.slow_read_started.wait()
                await edge.west_read_started.wait()
            assert not pending.done()
        finally:
            edge.release_read.set()
            reply: Final = await pending
        assert reply.status_code == 200, reply.text
        status: Final = FleetTeamStatus.model_validate(reply.json())
        assert [(target.dataplane_id, target.state) for target in status.dataplanes] == [
            ("east", "applied"),
            ("west", "applied"),
        ]


@pytest.mark.asyncio
async def test_fleet_team_restart_after_remote_commit_does_not_write_twice(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalTeams(pause_after_commit=True, slow_read="west.test")
    settings: Final = _fleet_settings(services)
    async with _fleet_replica(settings, edge) as before:
        path: Final = await _adopt(before)
        changed: Final = await _put(before, path, 30)
        async with asyncio.timeout(20):
            await edge.committed.wait()
        pending_reply: Final = await before.get(f"{path}/status")
        assert pending_reply.status_code == 200, pending_reply.text
        pending: Final = FleetTeamStatus.model_validate(pending_reply.json())
        assert tuple(target.applied_revision for target in pending.dataplanes) == (None, None)
        assert edge.writes == [("east.test", {"team_id": "east-team", "max_budget": 30})]
    edge.pause_after_commit = False
    edge.release_read.set()
    async with _fleet_replica(settings, edge) as after:
        recovered: Final = await _wait_status(after, path, changed.revision, ("applied", "applied"))
        assert tuple(target.applied_revision for target in recovered.dataplanes) == (changed.revision, changed.revision)
        assert edge.writes == [
            ("east.test", {"team_id": "east-team", "max_budget": 30}),
            ("west.test", {"team_id": "west-team", "max_budget": 30}),
        ]


@pytest.mark.asyncio
async def test_migration_job_waits_for_the_postgres_advisory_lock(services: Services) -> None:
    engine: Final = engine_for(services.url)
    try:
        async with engine.begin() as holder:
            await holder.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ADVISORY_LOCK})
            migrating: Final = asyncio.create_task(asyncio.to_thread(migrate, services.url))
            async with asyncio.timeout(30):
                async with engine.connect() as observer:
                    while True:
                        waiting: Final = await observer.scalar(
                            text(
                                "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' "
                                "AND classid = :high AND objid = :low AND NOT granted)"
                            ),
                            {"high": ADVISORY_LOCK >> 32, "low": ADVISORY_LOCK & 0xFFFFFFFF},
                        )
                        if waiting:
                            break
            assert not migrating.done()
        await migrating
        assert await PostgresStore(engine).current()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_real_postgres_redis_workers_propagate_encrypted_dataplanes_roles_and_deletes(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    settings: Final = ControlPlaneSettings.model_validate(
        {
            "LITELLM_MASTER_KEY": MASTER_KEY,
            "database_url": services.url,
            "redis_url": services.redis_url,
            "CONTROL_PLANE_SALT_KEY": "integration-encryption-key",
            "config_stream": services.stream_name,
            "audit_sinks": (),
        }
    )
    first: Final = build_container(settings)
    second: Final = build_container(settings)
    redis: Final = Redis.from_url(services.redis_url.get_secret_value(), decode_responses=True)
    store: Final = PostgresStore.build(services.url)
    app_first: Final = create_app(first, Licensed())
    app_second: Final = create_app(second, Licensed())
    try:
        async with app_first.router.lifespan_context(app_first), app_second.router.lifespan_context(app_second):
            async with (
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app_first), base_url="http://writer") as writer,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app_second), base_url="http://reader") as reader,
            ):
                headers: Final = {"Authorization": f"Bearer {MASTER_KEY}"}
                changed: Final = await writer.put(
                    "/api/v1/dataplanes/live",
                    headers=headers,
                    json={
                        "url": "https://runtime.test",
                        "service_token": {"token": "must-not-persist-in-plaintext"},
                    },
                )
                assert changed.status_code == 200, changed.text
                await eventually(
                    lambda: first.registry.get("live") is not None and second.registry.get("live") is not None
                )
                seen: Final = await reader.get("/api/v1/dataplanes/live", headers=headers)
                assert seen.json() == changed.json()
                async with store.engine.connect() as connection:
                    persisted: Final = await connection.scalar(
                        select(dataplanes.c.spec).where(dataplanes.c.id == "live")
                    )
                published: Final = await redis.xrange(services.stream_name)
                assert "must-not-persist-in-plaintext" not in json.dumps(persisted) + str(published)
                role: Final = await writer.put(
                    "/api/v1/roles/live-reader", headers=headers, json={"scopes": ["usage:read"]}
                )
                assert role.status_code == 200, role.text
                await eventually(lambda: "live-reader" in second.policy.names)
                assert tuple(scope.value for scope in second.policy.scopes_for("live-reader")) == ("usage:read",)
                deleted: Final = await writer.delete("/api/v1/dataplanes/live", headers=headers)
                assert deleted.status_code == 204, deleted.text
                await eventually(lambda: first.registry.get("live") is None and second.registry.get("live") is None)
                assert (await reader.get("/api/v1/dataplanes/live", headers=headers)).status_code == 404
                async with store.transaction() as transaction:
                    rows: Final = await transaction.load()
                assert tuple(row.change.name for row in rows) == ("live-reader",)
    finally:
        await redis.aclose()
        await store.close()


@dataclass(frozen=True, slots=True)
class PausedDeleteStream:
    delegate: ConfigStream
    deleting: asyncio.Event
    release: asyncio.Event

    async def append(self, change: Change) -> str:
        if change.op == "delete":
            self.deleting.set()
            await self.release.wait()
        return await self.delegate.append(change)

    async def read(self, after: str) -> tuple[Entry, ...]:
        return await self.delegate.read(after)

    async def close(self) -> None:
        await self.delegate.close()


@pytest.mark.asyncio
async def test_concurrent_role_delete_and_inherit_cannot_commit_an_orphan(services: Services) -> None:
    await asyncio.to_thread(migrate, services.url)
    settings: Final = ControlPlaneSettings.model_validate(
        {
            "LITELLM_MASTER_KEY": MASTER_KEY,
            "database_url": services.url,
            "redis_url": services.redis_url,
            "CONTROL_PLANE_SALT_KEY": "integration-key",
            "audit_sinks": (),
        }
    )
    stream: Final = PausedDeleteStream(
        RedisStream.build(services.redis_url, services.stream_name, 100),
        asyncio.Event(),
        asyncio.Event(),
    )
    first: Final = build_container(settings, config_stream=stream)
    second: Final = build_container(settings, config_stream=stream)
    first.runtime_config.ready = second.runtime_config.ready = True
    store: Final = PostgresStore.build(services.url)
    headers: Final = {"Authorization": "Bearer " + MASTER_KEY}
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(first, Licensed())), base_url="http://delete"
            ) as deleting,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(second, Licensed())), base_url="http://inherit"
            ) as inheriting,
        ):
            seeded: Final = await deleting.put("/api/v1/roles/parent", headers=headers, json={"scopes": []})
            assert seeded.status_code == 200, seeded.text
            delete: Final = asyncio.create_task(deleting.delete("/api/v1/roles/parent", headers=headers))
            async with asyncio.timeout(30):
                await stream.deleting.wait()
            child: Final = asyncio.create_task(
                inheriting.put(
                    "/api/v1/roles/child",
                    headers=headers,
                    json={"inherits": ["parent"]},
                )
            )
            try:
                async with asyncio.timeout(30):
                    async with store.engine.connect() as observer:
                        while not child.done():
                            waiting: Final = await observer.scalar(
                                text(
                                    "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' "
                                    "AND classid = :high AND objid = :low AND NOT granted)"
                                ),
                                {"high": ADVISORY_LOCK >> 32, "low": ADVISORY_LOCK & 0xFFFFFFFF},
                            )
                            if waiting:
                                break
            finally:
                stream.release.set()
            removed, refused = await asyncio.gather(delete, child)
            assert removed.status_code == 204, removed.text
            assert refused.status_code == 400, refused.text
            async with store.transaction() as transaction:
                assert await transaction.load() == ()
    finally:
        stream.release.set()
        await first.runtime_config.close()
        await second.runtime_config.close()
        await store.close()


@dataclass
class _RegionalInventory:
    budgets: dict[str, float | None] = field(default_factory=lambda: {"east-team": None})
    offline: set[str] = field(default_factory=set)
    refuse_writes: bool = False

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        params: Sequence[tuple[str, str]] | None = None,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float,
    ) -> AsyncIterator[httpx.Response]:
        request: Final = httpx.Request(method, url, params=params, headers=headers)
        host: Final = request.url.host
        if host in self.offline:
            raise httpx.ConnectError("regional proxy stopped", request=request)
        teams: Final = [
            {"team_id": "east-team", "team_alias": "engineering"},
            {"team_id": "east-shadow", "team_alias": "created-out-of-band"},
        ]
        alias: Final = request.url.params.get("team_alias")
        match request.url.path:
            case "/v2/team/list":
                listed: Final = [team for team in teams if alias is None or team["team_alias"] == alias]
                yield httpx.Response(200, json={"teams": listed, "total_pages": 1}, request=request)
            case "/team/info":
                budget: Final = {"max_budget": self.budgets["east-team"], "budget_duration": "7d"}
                yield httpx.Response(200, json={"team_info": budget}, request=request)
            case "/team/update":
                assert json is not None
                if self.refuse_writes:
                    yield httpx.Response(500, request=request)
                    return
                self.budgets["east-team"] = json.get("max_budget")  # pyright: ignore[reportArgumentType]
                yield httpx.Response(200, json={"team_id": "east-team"}, request=request)
            case "/model/info":
                rogue: Final = {"model_name": "shadow-gpt", "model_info": {"id": "east-rogue"}}
                yield httpx.Response(200, json={"data": [rogue]}, request=request)
            case "/key/fleet/list":
                after: Final = request.url.params.get("after")
                page: Final = (
                    {"keys": [{"key_id": "east-key-1", "key_alias": "finance"}], "next_after": "east-key-1"}
                    if after is None
                    else {"keys": [{"key_id": "east-key-2", "key_alias": None}], "next_after": None}
                )
                yield httpx.Response(200, json=page, request=request)
            case _:
                raise AssertionError(f"unexpected regional call {method} {request.url.path}")


@pytest.mark.asyncio
async def test_fleet_drift_lists_drifted_fields_unmanaged_objects_and_unreachable_dataplanes(
    services: Services,
) -> None:
    await asyncio.to_thread(migrate, services.url)
    edge: Final = _RegionalInventory(offline={"west.test"})
    settings: Final = _fleet_settings(services)
    policy: Final = build_policy({})
    assert isinstance(policy, RolePolicy)
    codec: Final = SessionTokenCodec(MASTER_KEY, settings.session_issuer, timedelta(minutes=5), policy)
    viewer: Final = build_principal(
        policy, "east-viewer", None, frozenset({VIEWER_ROLE}), None, frozenset({"east"}), "session"
    )
    async with _fleet_replica(settings, edge) as client:
        adopted: Final = await client.post(
            f"{_FLEET}/adopt", json={"team_alias": "engineering", "dataplanes": ["east"]}
        )
        assert adopted.status_code == 200, adopted.text
        fleet_team_id: Final = adopted.json()["fleet_team_id"]
        path: Final = f"{_FLEET}/{fleet_team_id}"
        saved: Final = await _put(client, path, 10)
        await _wait_status(client, path, saved.revision, ("applied",))
        edge.refuse_writes = True
        edge.budgets["east-team"] = 99

        report: Final = await client.get("/api/v1/fleet/drift")
        teams_only: Final = await client.get("/api/v1/fleet/drift", params={"kind": "team", "dataplane": "east"})
        viewed: Final = await client.get(
            "/api/v1/fleet/drift", headers={"Authorization": f"Bearer {codec.mint(viewer)}"}
        )

    assert report.status_code == 200, report.text
    assert report.json() == {
        "items": [
            {
                "kind": "team",
                "dataplane_id": "east",
                "regional_id": "east-team",
                "name": "engineering",
                "fleet_id": fleet_team_id,
                "state": "drifted",
                "fields": ["max_budget"],
                "error": None,
            },
            {
                "kind": "team",
                "dataplane_id": "east",
                "regional_id": "east-shadow",
                "name": "created-out-of-band",
                "fleet_id": None,
                "state": "unmanaged",
                "fields": [],
                "error": None,
            },
            {
                "kind": "model",
                "dataplane_id": "east",
                "regional_id": "east-rogue",
                "name": "shadow-gpt",
                "fleet_id": None,
                "state": "unmanaged",
                "fields": [],
                "error": None,
            },
            *(
                {
                    "kind": "key",
                    "dataplane_id": "east",
                    "regional_id": key_id,
                    "name": alias,
                    "fleet_id": None,
                    "state": "unmanaged",
                    "fields": [],
                    "error": None,
                }
                for key_id, alias in (("east-key-1", "finance"), ("east-key-2", None))
            ),
        ],
        "partial": True,
        "unreachable": [{"id": "west", "reason": "Dataplane could not be reached."}],
    }
    assert teams_only.status_code == 200, teams_only.text
    assert [item["regional_id"] for item in teams_only.json()["items"]] == ["east-team", "east-shadow"]
    assert teams_only.json()["partial"] is False
    assert viewed.status_code == 200, viewed.text
    assert viewed.json() == {"items": [report.json()["items"][0]], "partial": False, "unreachable": []}
