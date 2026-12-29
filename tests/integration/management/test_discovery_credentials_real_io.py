"""Discovery reading LiteLLM's credentials: real Postgres, the real credentials API and a real scan child."""

import asyncio
import json
import logging
import os
from asyncio import subprocess as asyncio_subprocess
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Final, Literal
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_discovery.api import router as discovery_router
from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.credentials import Lookup, environment
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Result, Unavailable
from litellm.proxy.agent_discovery.scheduler import execute, schedule, shut_down
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, sync
from litellm.proxy.agent_discovery.startup import credential_lookup, lifespan
from litellm.proxy.agent_discovery.supervisor import scan as child_scan
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.credential_endpoints.endpoints import router as credential_router
from litellm.proxy.proxy_server import ProxyConfig
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.database import Database
from tests.integration.management._discovery import (
    AWS,
    credential,
    inventory_rows,
    saved,
)
from tests.integration.management._discovery_cloud import aws_reply, fake_cloud
from tests.integration.management._discovery_scans import require_claim
from tests.integration.management._discovery_startup import isolated_store
from tests.unit.proxy.agent_endpoints.discovery_switch import switch_discovery

pytestmark: Final = pytest.mark.asyncio

SECRETS: Final = ("AKIAFIRSTVALUE", "first-secret-value", "AKIASECONDVALUE", "second-secret-value")
FIRST: Final = {"aws_access_key_id": SECRETS[0], "aws_secret_access_key": SECRETS[1]}
SECOND: Final = {"aws_access_key_id": SECRETS[2], "aws_secret_access_key": SECRETS[3]}


def child_environment(values: Mapping[str, str]) -> Mapping[str, str]:
    return {"AWS_ACCESS_KEY_ID": values["aws_access_key_id"], "AWS_SECRET_ACCESS_KEY": values["aws_secret_access_key"]}


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


@pytest.fixture
def name() -> str:
    return f"Finance Team / {uuid4().hex[:8]}"


class Replica:
    """One proxy's database client, with the credentials API on it."""

    def __init__(self, prisma: PrismaClient, api: AsyncClient) -> None:
        self.prisma = prisma
        self.api = api
        self.made = set[str]()

    def lookup(self, store: Store) -> Store:
        return replace(store, credential=credential_lookup(lambda: self.prisma))

    async def add(self, name: str, values: Mapping[str, object]) -> str:
        response: Final = await self.api.post(
            "/credentials", json={"credential_name": name, "credential_values": values, "credential_info": {}}
        )
        assert response.status_code == 200, response.text
        self.made.add(name)
        return response.text

    async def rotate(self, name: str, values: Mapping[str, object]) -> None:
        response: Final = await self.api.patch(
            f"/credentials/{name}", json={"credential_name": name, "credential_values": values, "credential_info": {}}
        )
        assert response.status_code == 200, response.text

    async def delete(self, name: str) -> None:
        response: Final = await self.api.delete(f"/credentials/{name}")
        assert response.status_code == 200, response.text
        self.made.discard(name)


@asynccontextmanager
async def database(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Replica]:
    monkeypatch.setenv("LITELLM_SALT_KEY", "discovery-credential-tests")
    url: Final = os.environ["DATABASE_URL"]
    reader_url: Final = os.environ.get("DATABASE_URL_READ_REPLICA")
    prisma: Final = PrismaClient(url, ProxyLogging(DualCache()))
    await prisma.connect()
    opened: Final = await Database.open(prisma, url, reader_url, writer_connections=2, reader_connections=2)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    app: Final = FastAPI()
    app.include_router(credential_router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        replica: Final = Replica(prisma, api)
        try:
            yield replica
        finally:
            for made in tuple(replica.made):
                await api.delete(f"/credentials/{made}")
            await opened.aclose()


class Scans:
    """Run the next scan with the real child against a fake AWS, and keep what each child was given."""

    def __init__(self) -> None:
        self.given = list[Mapping[str, str]]()

    async def run(self, store: Store, source_id: UUID) -> tuple[str | None, str | None]:
        with fake_cloud(lambda method, url: aws_reply(url, ("billing",))) as endpoint:

            async def scan(source: DiscoverySource, environment: Mapping[str, str]) -> Result:
                self.given.append(dict(environment))
                return await child_scan(source, {**environment, **endpoint})

            await sync(store, source_id)
            loop: Final = asyncio.get_running_loop()
            requested: Final = loop.time()
            await execute(store, await require_claim(store), requested, scan)
        record: Final = await saved(store, source_id)
        return record.result, record.error


async def test_a_config_credential_with_environment_references_reaches_the_child(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("FINANCE_AWS_KEY", SECRETS[0])
    monkeypatch.setenv("FINANCE_AWS_SECRET", SECRETS[1])
    values: Final = {
        "aws_access_key_id": "os.environ/FINANCE_AWS_KEY",
        "aws_secret_access_key": "os.environ/FINANCE_AWS_SECRET",
    }
    listed: Final = [{"credential_name": name, "credential_values": values, "credential_info": {}}]
    proxy_config: Final = ProxyConfig()
    config: Final = proxy_config._check_for_os_environ_vars({"credential_list": listed})  # pyright: ignore[reportPrivateUsage]  # how startup reads os.environ/ values
    monkeypatch.setattr(litellm, "credential_list", proxy_config.load_credential_list(config))
    source: Final = await create(store, AWS.model_copy(update={"credential_name": name}))
    scans: Final = Scans()
    assert await scans.run(store, source.source_id) == ("succeeded", None)
    assert scans.given == [child_environment(FIRST)]


async def test_a_saved_credential_works_on_another_replica_and_after_a_restart(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    async with database(monkeypatch) as replica:
        await replica.add(name, FIRST)
        # The other replica, or this one restarted: nothing in memory.
        monkeypatch.setattr(litellm, "credential_list", [])
        other: Final = replica.lookup(store)
        source: Final = await create(other, AWS.model_copy(update={"credential_name": name}))
        scans: Final = Scans()
        assert await scans.run(other, source.source_id) == ("succeeded", None)
        assert scans.given == [child_environment(FIRST)]


async def test_the_started_proxy_reads_a_saved_credential(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    async with database(monkeypatch) as replica:
        await replica.add(name, FIRST)
        monkeypatch.setattr(litellm, "credential_list", [])
        app: Final = FastAPI()
        async with lifespan(app, lambda: replica.prisma):
            running: Final[object] = getattr(app.state, "discovery", None)
            assert isinstance(running, Store)
            source: Final = AWS.model_copy(update={"credential_name": name})
            assert await environment(source, running.credential) == child_environment(FIRST)


@pytest.mark.parametrize("marked_down", [False, True])
async def test_a_saved_credential_is_read_from_the_writer_when_the_read_replica_lags(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str, marked_down: bool
) -> None:
    url: Final = os.environ["DATABASE_URL"].partition("?")[0]
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as db:
        await db.execute("DROP SCHEMA IF EXISTS lagging CASCADE")
        await db.execute("CREATE SCHEMA lagging")
        await db.execute(
            'CREATE TABLE lagging."LiteLLM_CredentialsTable" (LIKE "LiteLLM_CredentialsTable" INCLUDING ALL)'
        )
    monkeypatch.setenv("DATABASE_URL_READ_REPLICA", url + "?schema=lagging")
    async with database(monkeypatch) as replica:
        await replica.add(name, FIRST)
        # The proxy marks its writer down after a failed connect, and can be slow to clear it.
        monkeypatch.setattr(replica.prisma.db, "_writer_unavailable", marked_down)
        source: Final = AWS.model_copy(update={"credential_name": name})
        assert await environment(source, replica.lookup(store).credential) == child_environment(FIRST)


@pytest.mark.parametrize("memory", ["stale", "reloaded"])
async def test_a_key_rotated_on_one_replica_is_used_by_the_next_scan_on_another(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str, memory: Literal["stale", "reloaded"]
) -> None:
    async with database(monkeypatch) as replica:
        await replica.add(name, FIRST)
        other: Final = replica.lookup(store)
        source: Final = await create(other, AWS.model_copy(update={"credential_name": name}))
        scans: Final = Scans()
        assert await scans.run(other, source.source_id) == ("succeeded", None)
        before: Final = list(litellm.credential_list)
        await replica.rotate(name, SECOND)
        if memory == "stale":
            # Without store_model_in_db the other replica's copy is never reloaded.
            monkeypatch.setattr(litellm, "credential_list", before)
        assert await scans.run(other, source.source_id) == ("succeeded", None)
        assert scans.given == [child_environment(FIRST), child_environment(SECOND)]


@pytest.mark.parametrize("memory", ["stale", "reloaded"])
async def test_a_deleted_credential_is_denied_and_recovers_when_added_back(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str, memory: Literal["stale", "reloaded"]
) -> None:
    async with database(monkeypatch) as replica:
        await replica.add(name, FIRST)
        other: Final = replica.lookup(store)
        source: Final = await create(other, AWS.model_copy(update={"credential_name": name}))
        scans: Final = Scans()
        assert await scans.run(other, source.source_id) == ("succeeded", None)
        kept: Final = await inventory_rows(other, source.source_id)
        before: Final = list(litellm.credential_list)
        await replica.delete(name)
        if memory == "stale":
            # The other replica still holds the copy it had before the delete.
            monkeypatch.setattr(litellm, "credential_list", before)
        assert await scans.run(other, source.source_id) == ("failed", "denied")
        assert await inventory_rows(other, source.source_id) == kept != {}
        await replica.add(name, SECOND)
        assert await scans.run(other, source.source_id) == ("succeeded", None)
        assert scans.given == [child_environment(FIRST), child_environment(SECOND)]


@pytest.mark.parametrize(
    "values",
    [
        {"aws_access_key_id": "id"},
        {"aws_access_key_id": "", "aws_secret_access_key": "secret"},
        {"aws_access_key_id": 7, "aws_secret_access_key": "secret"},
        {"aws_access_key_id": "os.environ/DISCOVERY_UNSET", "aws_secret_access_key": "secret"},
        {"tenant_id": "t", "client_id": "c", "client_secret": "s"},
        None,
    ],
    ids=["missing", "empty", "not a string", "stored reference", "another cloud", "no credential"],
)
async def test_a_credential_that_stops_being_usable_refuses_changes_and_keeps_the_last_list(
    store: Store, monkeypatch: pytest.MonkeyPatch, name: str, values: Mapping[str, object] | None
) -> None:
    # The proxy's own cloud access, which a scan must never fall back to.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "proxy-own")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "proxy-own")
    monkeypatch.delenv("DISCOVERY_UNSET", raising=False)
    monkeypatch.setattr(litellm, "credential_list", [credential(name, FIRST), credential("other", FIRST)])
    source: Final = await create(store, AWS.model_copy(update={"credential_name": name}))
    scans: Final = Scans()
    assert await scans.run(store, source.source_id) == ("succeeded", None)
    kept: Final = await inventory_rows(store, source.source_id)

    monkeypatch.setattr(litellm, "credential_list", [] if values is None else [credential(name, values)])
    second: Final = AWS.model_copy(update={"name": "west", "region": "us-west-2", "credential_name": name})
    with pytest.raises(ValueError, match="Unknown credential"):
        await create(store, second)
    with pytest.raises(ValueError, match="Unknown credential"):
        await edit(store, source.source_id, DiscoverySourceEdit(revision=1, credential_name=name))
    assert await scans.run(store, source.source_id) == ("failed", "denied")
    assert len(scans.given) == 1
    assert await inventory_rows(store, source.source_id) == kept != {}
    await edit(store, source.source_id, DiscoverySourceEdit(revision=1, state="paused"))
    with pytest.raises(ValueError, match="Unknown credential"):
        await edit(store, source.source_id, DiscoverySourceEdit(revision=2, state="active"))


async def down(name: str) -> None:
    raise ConnectionError("database down")


async def hung(name: str) -> None:
    await asyncio.Event().wait()


@pytest.fixture(autouse=True)
def discovery_on(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_discovery(monkeypatch, True)


def admin_api(store: Store) -> AsyncClient:
    app: Final = FastAPI()
    app.include_router(discovery_router)
    app.state.discovery = store
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"
    )
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test/v1/agents/discovery/")


@pytest.mark.parametrize("lookup", [down, hung])
async def test_a_credential_that_cannot_be_read_is_a_503_and_a_short_retry(store: Store, lookup: Lookup) -> None:
    source: Final = await create(store, AWS)
    broken: Final = replace(store, credential=lookup)
    second: Final = AWS.model_copy(update={"name": "west", "region": "us-west-2"})
    with pytest.raises(Unavailable):
        await create(broken, second)
    async with admin_api(broken) as api:
        response: Final = await api.post("sources", json=second.model_dump(exclude_none=True))
        assert (response.status_code, response.json()["detail"]["code"]) == (503, "unavailable")
    scans: Final = Scans()
    assert await scans.run(broken, source.source_id) == ("failed", "transient")
    assert scans.given == []
    record: Final = await saved(store, source.source_id)
    assert record.attempted is not None and record.retry_after is None
    assert (record.due - record.attempted).total_seconds() < 120


async def test_shutdown_does_not_wait_for_a_lookup_that_hangs(store: Store) -> None:
    await create(store, AWS)
    asked: Final = asyncio.Event()

    async def waiting(name: str) -> None:
        asked.set()
        await asyncio.Event().wait()

    async def available() -> bool:
        return True

    task: Final = asyncio.create_task(schedule(replace(store, credential=waiting), controls_available=available))
    await asyncio.wait_for(asked.wait(), 10)
    await asyncio.wait_for(shut_down(task), 3)
    assert task.done()


async def test_a_name_with_capitals_spaces_and_slashes_can_be_created_edited_and_listed(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    name: Final = "Finance Team / US"
    moved: Final = "Sales/EU (read only)"
    monkeypatch.setattr(litellm, "credential_list", [credential(name), credential(moved)])
    async with admin_api(store) as api:
        body: Final = {**AWS.model_dump(exclude_none=True), "credential_name": name}
        created: Final = await api.post("sources", json=body)
        assert created.status_code == 201, created.text
        edited: Final = await api.patch(
            f"sources/{created.json()['source_id']}", json={"revision": 1, "credential_name": moved}
        )
        assert edited.status_code == 200, edited.text
        (listed,) = (await api.get("sources")).json()["sources"]
        assert listed["credential_name"] == moved
        refused: Final = await api.post("sources", json={**body, "credential_name": "absent", "region": "us-west-2"})
        assert (refused.status_code, refused.json()["detail"]["code"]) == (400, "invalid_input")


async def test_no_credential_value_appears_in_logs_replies_or_child_arguments(
    store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    caplog.set_level(logging.DEBUG)
    started: Final = list[tuple[object, ...]]()
    real: Final = asyncio_subprocess.create_subprocess_exec

    async def spied(*arguments: object, **options: object):
        started.append(arguments)
        return await real(*arguments, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spied)
    monkeypatch.delenv("DISCOVERY_UNSET", raising=False)
    monkeypatch.setattr(litellm, "credential_list", [credential(name, FIRST)])
    scans: Final = Scans()
    async with admin_api(store) as api:
        body: Final = {**AWS.model_dump(exclude_none=True), "credential_name": name}
        created: Final = await api.post("sources", json=body)
        source_id: Final = UUID(created.json()["source_id"])
        assert await scans.run(store, source_id) == ("succeeded", None)
        monkeypatch.setattr(
            litellm, "credential_list", [credential(name, {**FIRST, "aws_access_key_id": "os.environ/DISCOVERY_UNSET"})]
        )
        assert await scans.run(store, source_id) == ("failed", "denied")
        refused: Final = await api.post("sources", json={**body, "region": "us-west-2"})
        listed: Final = await api.get("sources")
        inventory: Final = await api.get("inventory", params={"source_id": source_id})
    said: Final = "".join(
        [caplog.text, created.text, refused.text, listed.text, inventory.text, json.dumps([str(a) for a in started])]
    )
    assert started and not [secret for secret in SECRETS if secret in said]
