"""Discovery's scheduler and lifespan against real Postgres. The scan itself is a typed fake."""

import asyncio
import os
import sys
import time
from asyncio.subprocess import PIPE, Process
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from typing import Final
from uuid import UUID

import psycopg
import pytest

import litellm

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource, Failed
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.records import Record, Result, Unavailable
from litellm.proxy.agent_discovery.scheduler import Scan, execute, monitor, save, schedule, shut_down
from litellm.proxy.agent_discovery.sources import DiscoverySourceEdit, create, edit, stop
from litellm.proxy.agent_discovery.supervisor import scan as child_scan
from litellm.proxy.agent_discovery.supervisor import supervise
from tests.integration.management._discovery import (
    credential,
    AWS,
    OTHER,
    ROWS,
    Point,
    Pooler,
    Stall,
    age,
    inventory_rows,
    isolated_schema,
    isolated_store,
    migrate,
    saved,
)
from tests.integration.management._discovery_cloud import Reply, aws_reply, fake_cloud
from tests.integration.management._discovery_scans import require_claim, scan
from tests.unit.proxy.conftest import fips_mode, fips_openssl  # noqa: F401  # pytest fixtures

pytestmark: Final = pytest.mark.asyncio


FOUND: Final = (Agent(external_id="cloud", name="Billing"),)


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


@pytest.fixture
def source_schema(store: Store) -> Iterator[tuple[Store, psycopg.Connection]]:
    yield from isolated_schema(store)


async def available() -> bool:
    return True


def returns(result: Result) -> Scan:
    async def fake(source: DiscoverySource, environment: Mapping[str, str]) -> Result:
        return result

    return fake


class Endless:
    """A scan that only ends when the scheduler cancels it."""

    def __init__(self, on_cancel: Callable[[], Awaitable[None]] | None = None) -> None:
        self.started = asyncio.Event()
        self.ended = asyncio.Event()
        self._on_cancel = on_cancel

    async def __call__(self, source: DiscoverySource, environment: Mapping[str, str]) -> Result:
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            if self._on_cancel:
                await self._on_cancel()
            self.ended.set()
        return ()


@asynccontextmanager
async def running(
    store: Store, fake: Scan, controls: Callable[[], Awaitable[bool]] = available
) -> AsyncGenerator[asyncio.Task[None], None]:
    task: Final = asyncio.create_task(schedule(store, probe_interval=0.1, scan=fake, controls_available=controls))
    try:
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def eventually(condition: Callable[[], Awaitable[bool]], within: float = 45) -> None:
    async def poll() -> None:
        while not await condition():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), within)


async def finished(store: Store, source_id: UUID) -> Record:
    async def done() -> bool:
        record: Final = await saved(store, source_id)
        return record.result is not None and record.scan_id is None

    await eventually(done)
    return await saved(store, source_id)


async def test_scheduler_scans_publishes_and_purges_once_the_child_can_run(
    store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    source: Final = await create(store, AWS)
    async with store.transaction() as tx:
        await tx.db.execute(
            """INSERT INTO "LiteLLM_ResourceDiscoveryInventory"
            (source_id,resource_type,external_id,name,first_seen,last_seen,missing_since)
            SELECT %s,'agent','expired','Old',now(),now(),now()-interval '31 days'""",
            (source.source_id,),
        )
    ready: Final = asyncio.Event()

    async def controls() -> bool:
        return ready.is_set()

    async def warned() -> bool:
        return "Discovery cannot scan" in caplog.text

    async def purged() -> bool:
        return await inventory_rows(store, source.source_id) == {"cloud": False}

    async with running(store, returns(FOUND), controls):
        await eventually(warned)
        assert (await saved(store, source.source_id)).attempted is None
        ready.set()
        await eventually(purged)
    assert (await saved(store, source.source_id)).result == "succeeded"


async def test_scheduler_saves_a_failed_scan_with_its_wait(store: Store) -> None:
    source: Final = await create(store, AWS)
    async with running(store, returns(Failed(failure="throttled", wait=900))):
        record: Final = await finished(store, source.source_id)
    assert (record.result, record.error) == ("failed", "throttled")
    assert record.retry_after is not None and record.attempted is not None
    assert 895 < (record.retry_after - record.attempted).total_seconds() < 930


@pytest.mark.parametrize("missing", ["value", "credential"])
async def test_source_without_a_usable_credential_is_denied_without_a_scan(
    store: Store, missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Final = await create(store, AWS)
    monkeypatch.setattr(
        litellm, "credential_list", [] if missing == "credential" else [credential("qa", {"aws_access_key_id": "stub"})]
    )
    fake: Final = Endless()
    async with running(store, fake):
        record: Final = await finished(store, source.source_id)
    assert (record.result, record.error, record.retry_after) == ("failed", "denied", None)
    assert not fake.started.is_set()


async def test_scan_makes_no_database_call_per_page(store: Store) -> None:
    source: Final = await create(store, AWS)
    names: Final = tuple(f"agent{i:03}" for i in range(334))
    loop: Final = asyncio.get_running_loop()
    listings: Final[list[tuple[int, float]]] = []

    async with Pooler(os.environ["DATABASE_URL"], delay=0.03) as distant:

        def cloud(method: str, url: str) -> Reply:
            if "/runtimes/?" in url:
                listings.append((distant.connections, loop.time()))
            return aws_reply(url, names)

        with fake_cloud(cloud) as endpoint:

            async def scanned(listed: DiscoverySource, environment: Mapping[str, str]) -> Result:
                return await child_scan(listed, {**environment, **endpoint})

            async with running(replace(store, connection=distant.connection), scanned):
                assert (await finished(store, source.source_id)).result == "succeeded"
    assert len(listings) == 84
    (first, began), (last, ended) = listings[0], listings[-1]
    # Only the renewal, once every five seconds, connects while the child reads.
    assert last - first <= 1 + (ended - began) // 5
    assert len(await inventory_rows(store, source.source_id)) == 334


@pytest.mark.parametrize("ending", ["stop", "edit"])
async def test_lost_claim_ends_the_child(store: Store, ending: str) -> None:
    source: Final = await create(store, AWS)
    await scan(store, source, ROWS[:1])
    await edit(store, source.source_id, DiscoverySourceEdit(revision=1, name="due-again"))
    fake: Final = Endless()
    async with running(store, fake):
        await asyncio.wait_for(fake.started.wait(), 10)
        if ending == "stop":
            await stop(store, True, "operator")
        else:
            await edit(store, source.source_id, DiscoverySourceEdit(revision=2, state="paused"))
        await asyncio.wait_for(fake.ended.wait(), 10)
        record: Final = await saved(store, source.source_id)
    assert (record.result, record.error, record.scan_id) == ("cancelled", None, None)
    assert await inventory_rows(store, source.source_id) == {"000": False}


_RENEWAL_TRIGGER: Final = """CREATE TRIGGER renewal BEFORE UPDATE OF expires ON "LiteLLM_ResourceDiscoverySource"
    FOR EACH ROW WHEN (OLD.scan_id IS NOT NULL AND NEW.scan_id IS NOT NULL) EXECUTE PROCEDURE renewal()"""


async def test_short_database_outage_does_not_end_a_scan(source_schema: tuple[Store, psycopg.Connection]) -> None:
    isolated, db = source_schema
    migrate(db)
    source: Final = await create(isolated, AWS)
    db.execute("""CREATE SEQUENCE renewals;
        CREATE FUNCTION renewal() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN IF nextval('renewals')=1 THEN RAISE EXCEPTION 'renewal failed'; END IF; RETURN NEW; END $$""")
    db.execute(_RENEWAL_TRIGGER)

    async def outlasting(scanned: DiscoverySource, environment: Mapping[str, str]) -> Result:
        while db.execute("SELECT last_value, is_called FROM renewals").fetchone() != (2, True):
            await asyncio.sleep(0.05)
        return FOUND

    async with running(isolated, outlasting):
        record: Final = await finished(isolated, source.source_id)
    assert record.result == "succeeded"


@pytest.mark.parametrize(
    "renewal",
    ["RAISE EXCEPTION 'renewal failed'", "PERFORM pg_sleep(30)"],
    ids=["rejected", "stalled"],
)
async def test_child_ends_before_its_claim(source_schema: tuple[Store, psycopg.Connection], renewal: str) -> None:
    isolated, db = source_schema
    migrate(db)
    await create(isolated, AWS)
    db.execute(f"CREATE FUNCTION renewal() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN {renewal}; RETURN NEW; END $$")
    db.execute(_RENEWAL_TRIGGER)
    left: Final[list[float]] = []

    async def measure() -> None:
        row: Final = db.execute(
            'SELECT extract(epoch FROM expires-clock_timestamp()) FROM "LiteLLM_ResourceDiscoverySource"'
        ).fetchone()
        assert row
        left.append(float(row[0]))

    fake: Final = Endless(measure)
    async with running(isolated, fake):
        await asyncio.wait_for(fake.ended.wait(), 40)
    assert 4 < left[0] < 10


async def test_short_outage_while_saving_is_retried(store: Store) -> None:
    source: Final = await create(store, AWS)
    outage: Final[list[Exception]] = []

    def recovering() -> tuple[str, str | None]:
        if outage:
            raise outage.pop()
        return store.connection()

    async def dropping(scanned: DiscoverySource, environment: Mapping[str, str]) -> Result:
        outage.extend((psycopg.OperationalError("down"), psycopg.errors.ReadOnlySqlTransaction(), Unavailable()))
        return FOUND

    async with running(replace(store, connection=recovering), dropping):
        assert (await finished(store, source.source_id)).result == "succeeded"
    assert not outage


@pytest.mark.parametrize(
    ("refusal", "error"),
    [("RAISE EXCEPTION 'cannot publish'", "internal"), ("PERFORM pg_sleep(60)", "timeout")],
    ids=["refused_for_good", "never_in_time"],
)
async def test_slow_publication_is_recorded(
    source_schema: tuple[Store, psycopg.Connection], refusal: str, error: str
) -> None:
    isolated, db = source_schema
    migrate(db)
    source: Final = await create(isolated, AWS)
    await scan(isolated, source, ROWS[:1])
    await edit(isolated, source.source_id, DiscoverySourceEdit(revision=1, name="due-again"))
    db.execute(f"""CREATE FUNCTION reject_inventory() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN {refusal}; RETURN NEW; END $$;
        CREATE TRIGGER reject_inventory BEFORE INSERT ON "LiteLLM_ResourceDiscoveryInventory"
        FOR EACH ROW EXECUTE PROCEDURE reject_inventory()""")

    async def failed() -> bool:
        return (await saved(isolated, source.source_id)).result == "failed"

    async with running(isolated, returns(FOUND)):
        await eventually(failed)
    record: Final = await saved(isolated, source.source_id)
    assert (record.error, record.scan_id, record.failures, record.retry_after) == (error, None, 1, None)
    assert await inventory_rows(isolated, source.source_id) == {"000": False}


async def test_shutdown_frees_the_slot(store: Store) -> None:
    source: Final = await create(store, AWS)
    fake: Final = Endless()
    async with running(store, fake):
        await asyncio.wait_for(fake.started.wait(), 10)
    assert fake.ended.is_set()
    record: Final = await saved(store, source.source_id)
    assert (record.result, record.scan_id, record.crashes, record.failures) == ("cancelled", None, 0, 0)
    async with store.transaction(read=True) as tx:
        assert record.retry_after is not None and 50 < (record.retry_after - tx.now).total_seconds() <= 60


async def test_repeated_cancellation_does_not_interrupt_reaping(store: Store) -> None:
    source: Final = await create(store, AWS)
    reaping: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def reap() -> None:
        reaping.set()
        await release.wait()

    fake: Final = Endless(reap)
    async with running(store, fake) as task:
        await asyncio.wait_for(fake.started.wait(), 10)
        task.cancel()
        await asyncio.wait_for(reaping.wait(), 5)
        task.cancel()
        done, _ = await asyncio.wait((task,), timeout=0.2)
        assert not done
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert fake.ended.is_set()
    assert (await saved(store, source.source_id)).scan_id is None


async def test_shutdown_gives_up_on_a_locked_claim(store: Store) -> None:
    source: Final = await create(store, AWS)
    fake: Final = Endless()
    loop: Final = asyncio.get_running_loop()
    async with running(store, fake) as task:
        await asyncio.wait_for(fake.started.wait(), 10)
        async with store.transaction():
            began: Final = loop.time()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)
            assert loop.time() - began < 4
    assert (await saved(store, source.source_id)).scan_id is not None


async def emitting() -> Process:
    """A real child that reports a page every two seconds for as long as it lives."""
    program: Final = (
        "import itertools, json, sys, time\n"
        "for page in itertools.count():\n"
        "    print(json.dumps({'agents': [], 'cursor': str(page)}), flush=True)\n"
        "    time.sleep(2)\n"
    )
    return await asyncio.create_subprocess_exec(sys.executable, "-I", "-c", program, stdin=PIPE, stdout=PIPE)


# The connection the scheduler opens for each operation: 1 looks for work, 2 claims, 3 renews or finishes, 4 purges.
# Release, the fifth, has a test of its own below.
_CONNECTION: Final = {"claim": 2, "renew": 3, "finish": 3, "purge": 4}


async def expired_row(store: Store, source_id: UUID) -> None:
    async with store.transaction() as tx:
        await tx.db.execute(
            """INSERT INTO "LiteLLM_ResourceDiscoveryInventory"
            (source_id,resource_type,external_id,name,first_seen,last_seen,missing_since)
            VALUES (%s,'agent','expired','Old',now(),now(),now()-interval '31 days')""",
            (source_id,),
        )


@pytest.mark.parametrize("point", ["first", "later", "commit"])
@pytest.mark.parametrize("operation", ["claim", "renew", "finish", "purge"])
async def test_silent_pooler_cannot_hold_the_scheduler(store: Store, operation: str, point: Point) -> None:
    source: Final = await create(store, AWS)
    if operation == "purge":
        await expired_row(store, source.source_id)
    loop: Final = asyncio.get_running_loop()
    children: Final[list[Process]] = []

    async def reading(listed: DiscoverySource, environment: Mapping[str, str]) -> Result:
        children.append(await emitting())
        return await supervise(children[0], listed)

    async def reaped() -> bool:
        return bool(children) and children[0].returncode is not None

    async def claim_ended() -> bool:
        # The release can still get through once the pooler heals. If not, the claim expires and is saved as a crash.
        record: Final = await saved(store, source.source_id)
        return (record.result, record.error) in (("cancelled", None), ("failed", "crash"))

    async def succeeded() -> bool:
        return (await saved(store, source.source_id)).result == "succeeded"

    async def purged() -> bool:
        return await inventory_rows(store, source.source_id) == {"cloud": False}

    fake: Final = reading if operation == "renew" else returns(FOUND)
    stall: Final = Stall(_CONNECTION[operation], point, onwards=operation == "renew")
    async with Pooler(os.environ["DATABASE_URL"], stall) as pooler:
        began: Final = loop.time()
        async with running(replace(store, connection=pooler.connection), fake):
            await asyncio.wait_for(pooler.stalled.wait(), 20)
            match operation:
                case "claim":
                    await eventually(succeeded, 30)
                case "renew":
                    await eventually(reaped, 40)
                    assert loop.time() - began < 30
                    pooler.heal()
                    await eventually(claim_ended, 25)
                case "finish":
                    await eventually(succeeded, 14)
                case _:
                    await eventually(purged, 25)


@pytest.mark.parametrize("point", ["first", "later", "commit"])
async def test_shutdown_abandons_a_silent_release(store: Store, point: Point) -> None:
    await create(store, AWS)
    fake: Final = Endless()
    loop: Final = asyncio.get_running_loop()
    async with Pooler(os.environ["DATABASE_URL"], Stall(3, point)) as pooler:
        task: Final = asyncio.create_task(
            schedule(replace(store, connection=pooler.connection), scan=fake, controls_available=available)
        )
        await asyncio.wait_for(fake.started.wait(), 10)
        began: Final = loop.time()
        task.cancel()
        done, _ = await asyncio.wait((task,), timeout=15)
        assert done and pooler.stalled.is_set() and fake.ended.is_set()
        assert loop.time() - began < 3.5


async def test_scheduler_goes_on_after_the_database_loses_the_reply_to_its_claim(store: Store) -> None:
    lost: Final = await create(store, AWS)
    other: Final = await create(store, OTHER)

    async def moved_on() -> bool:
        return (await saved(store, other.source_id)).result == "succeeded"

    async with Pooler(os.environ["DATABASE_URL"], Stall(2, "reply")) as pooler:
        async with running(replace(store, connection=pooler.connection), returns(FOUND)):
            await eventually(moved_on, 60)
    record: Final = await saved(store, lost.source_id)
    assert (record.result, record.error, record.scan_id) == ("failed", "crash", None)


async def test_renewal_that_cannot_connect_does_not_delay_the_cutoff(store: Store) -> None:
    await create(store, AWS)
    work: Final = await require_claim(store)
    loop: Final = asyncio.get_running_loop()
    ended: Final[list[float]] = []

    async def stamp() -> None:
        ended.append(loop.time())

    task: Final = asyncio.create_task(Endless(stamp)(AWS, {}))
    async with Pooler(os.environ["DATABASE_URL"], Stall(1, "login")) as pooler:
        # Claimed 19 seconds ago: the renewal at 5 seconds is still connecting when the cutoff comes at 6.
        began: Final = loop.time()
        watched: Final = monitor(replace(store, connection=pooler.connection), work, task, began - 19)
        with suppress(psycopg.Error, asyncio.TimeoutError):
            assert await asyncio.wait_for(watched, 20) is None
    assert ended[0] - began < 6.5


async def test_finished_scan_survives_a_database_error_during_renewal(store: Store) -> None:
    await create(store, AWS)
    work: Final = await require_claim(store)
    finishing: Final = asyncio.Event()

    async def completed() -> Result:
        await finishing.wait()
        return FOUND

    loop: Final = asyncio.get_running_loop()
    async with Pooler(os.environ["DATABASE_URL"], Stall(1, "later")) as pooler:
        task: Final = asyncio.create_task(completed())
        watching: Final = asyncio.create_task(
            monitor(replace(store, connection=pooler.connection), work, task, loop.time())
        )
        await asyncio.wait_for(pooler.stalled.wait(), 10)
        finishing.set()
        scanned: Final = await asyncio.wait_for(watching, 20)
    assert scanned is not None and scanned.result == FOUND


async def test_throttle_received_while_a_renewal_times_out_survives_lock_contention(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    renewing: Final = asyncio.Event()

    def noting() -> tuple[str, str | None]:
        renewing.set()
        return store.connection()

    async def throttled() -> Result:
        await renewing.wait()
        return Failed(failure="throttled", wait=90)

    task: Final = asyncio.create_task(throttled())
    async with store.transaction():
        # The renewal waits for this lock until Postgres gives up on it.
        scanned: Final = await asyncio.wait_for(
            monitor(replace(store, connection=noting), work, task, asyncio.get_running_loop().time()), 12
        )
    assert scanned is not None
    await save(store, work, scanned.result, scanned.held)
    record: Final = await saved(store, source.source_id)
    assert (record.error, record.scan_id) == ("throttled", None)
    assert record.retry_after is not None


async def test_known_wait_is_saved_after_an_outage_longer_than_the_claim(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    loop: Final = asyncio.get_running_loop()
    began: Final = loop.time()

    def down() -> tuple[str, str | None]:
        if loop.time() < began + 3:
            raise psycopg.OperationalError("down")
        return store.connection()

    # Claimed 29 seconds ago: the claim runs out one second into an outage of three.
    age(store, 29)
    await asyncio.wait_for(
        save(replace(store, connection=down), work, Failed(failure="throttled", wait=900), began - 29), 20
    )
    record: Final = await saved(store, source.source_id)
    async with store.transaction(read=True) as tx:
        assert record.retry_after is not None and 890 < (record.retry_after - tx.now).total_seconds() <= 900


async def test_outage_longer_than_the_wait_ends_the_retries(store: Store) -> None:
    await create(store, AWS)
    work: Final = await require_claim(store)

    def down() -> tuple[str, str | None]:
        raise psycopg.OperationalError("down")

    held: Final = asyncio.get_running_loop().time() - 29
    with pytest.raises(psycopg.OperationalError):
        await asyncio.wait_for(
            save(replace(store, connection=down), work, Failed(failure="throttled", wait=3), held), 8
        )


@pytest.mark.parametrize("operation", ["claim", "renew", "finish", "save"])
async def test_shutdown_ends_the_scheduler_while_the_database_is_silent(store: Store, operation: str) -> None:
    await create(store, AWS)
    children: Final[list[Process]] = []

    async def reading(listed: DiscoverySource, environment: Mapping[str, str]) -> Result:
        children.append(await emitting())
        return await supervise(children[0], listed)

    scans: Final[Mapping[str, Scan]] = {
        "claim": Endless(),
        "renew": reading,
        "finish": returns(FOUND),
        "save": returns(Failed(failure="throttled", wait=3600)),
    }
    connection: Final = _CONNECTION["claim" if operation == "claim" else "finish"]
    stall: Final = Stall(connection, "later", onwards=operation in ("renew", "save"))
    async with Pooler(os.environ["DATABASE_URL"], stall) as pooler:
        silent: Final = replace(store, connection=pooler.connection)
        task: Final = asyncio.create_task(schedule(silent, scan=scans[operation], controls_available=available))
        try:
            await asyncio.wait_for(pooler.stalled.wait(), 20)
            closing: Final = asyncio.create_task(shut_down(task))
            done, _ = await asyncio.wait((closing,), timeout=8)
            assert done and task.done()
            assert all(child.returncode is not None for child in children)
        finally:
            while not task.done():
                task.cancel()
                await asyncio.wait((task,), timeout=1)


async def test_a_renewal_that_lands_after_the_cutoff_leaves_no_claim(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    loop: Final = asyncio.get_running_loop()
    connections: Final[list[None]] = []

    def late() -> tuple[str, str | None]:
        # Blocks the loop, so the cutoff is overdue while the renewal that will succeed is still connecting.
        if not connections:
            time.sleep(1.5)
        connections.append(None)
        return store.connection()

    # Claimed 19 seconds ago: the renewal starts at 5 seconds and the cutoff comes at 6.
    await asyncio.wait_for(execute(replace(store, connection=late), work, loop.time() - 19, Endless()), 15)
    record: Final = await saved(store, source.source_id)
    assert (record.result, record.scan_id) == ("cancelled", None)


async def test_a_renewal_that_fails_at_the_cutoff_leaves_no_claim(
    source_schema: tuple[Store, psycopg.Connection],
) -> None:
    isolated, db = source_schema
    migrate(db)
    source: Final = await create(isolated, AWS)
    work: Final = await require_claim(isolated)
    db.execute("""CREATE FUNCTION renewal() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN PERFORM pg_sleep(30); RETURN NEW; END $$""")
    db.execute(_RENEWAL_TRIGGER)

    async def reaping() -> None:
        await asyncio.sleep(1)

    # Claimed 19 seconds ago: the renewal at 5 seconds gives up at the cutoff, while the scan is still ending.
    await asyncio.wait_for(execute(isolated, work, asyncio.get_running_loop().time() - 19, Endless(reaping)), 15)
    record: Final = await saved(isolated, source.source_id)
    assert (record.result, record.scan_id) == ("cancelled", None)


async def test_a_late_save_stores_what_is_left_of_the_wait(store: Store) -> None:
    source: Final = await create(store, AWS)
    work: Final = await require_claim(store)
    loop: Final = asyncio.get_running_loop()
    began: Final = loop.time()

    def down() -> tuple[str, str | None]:
        if loop.time() < began + 3:
            raise psycopg.OperationalError("down")
        return store.connection()

    await asyncio.wait_for(save(replace(store, connection=down), work, Failed(failure="throttled", wait=10), began), 15)
    record: Final = await saved(store, source.source_id)
    async with store.transaction(read=True) as tx:
        assert record.retry_after is not None and 5 < (record.retry_after - tx.now).total_seconds() <= 7
