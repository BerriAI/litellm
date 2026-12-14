import asyncio
import os
import random
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from threading import Lock
from typing import Final, TypeAlias
from urllib.parse import parse_qsl, urlencode, urlsplit

from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.scheduled_job_runs import (
    IntervalSchedule,
    JobResult,
    ScheduledJob,
    ScheduledJobRunner,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging

from .cloud import Retryable, Throttled
from .contracts import Page, Source
from .inventory import Inventory

Fetch: TypeAlias = Callable[[Source, str | None], Page]
MAX_PAGES_PER_TICK: Final = 10
SECONDS_PER_TICK: Final = 12


@asynccontextmanager
async def scheduler() -> AsyncGenerator[PrismaClient, None]:
    url: Final = urlsplit(os.environ["DISCOVERY_DATABASE_URL"])
    query: Final = urlencode({**dict(parse_qsl(url.query)), "connection_limit": "2", "pool_timeout": "2"})
    os.environ["DATABASE_URL"] = url._replace(query=query).geturl()
    os.environ.pop("DATABASE_URL_READ_REPLICA", None)
    client: Final = PrismaClient(os.environ["DATABASE_URL"], ProxyLogging(UserApiKeyCache()))
    try:
        await client.connect()
        yield client
    finally:
        await client.disconnect()


class Batch:
    def __init__(self, store: Inventory, fetch: Fetch) -> None:
        self._store = store
        self._fetch = fetch
        self._running = Lock()

    def run(self) -> None:
        deadline: Final = time.monotonic() + SECONDS_PER_TICK
        for _ in range(MAX_PAGES_PER_TICK):
            if time.monotonic() >= deadline:
                break
            claim = self._store.claim()
            if not claim:
                break
            if time.monotonic() >= deadline:
                self._store.defer(claim)
                break
            try:
                page = self._fetch(claim.source, claim.cursor)
            except PermissionError:
                self._store.fail(claim, "access_denied")
            except ValueError:
                self._store.fail(claim, "invalid_page")
            except OSError as error:
                delay = max(getattr(error, "retry_after", 0), random.randint(5, 10) * 2**claim.failures)
                kind = "throttled" if isinstance(error, Throttled) else "unavailable"
                self._store.fail(claim, kind, delay, shared=isinstance(error, Retryable))
            else:
                self._store.commit(claim, page)
        self._store.collect()

    def _run_once(self) -> JobResult:
        # A cancelled asyncio waiter cannot stop a blocking provider SDK call.
        if not self._running.acquire(blocking=False):
            return "FAILED"
        try:
            self.run()
            return "SUCCEEDED"
        finally:
            self._running.release()

    async def _start(self, _: PrismaClient) -> JobResult:
        return await asyncio.wait_for(asyncio.to_thread(self._run_once), timeout=25)

    def job(self) -> ScheduledJob:
        return ScheduledJob(
            name=self._store.worker_group,
            lock_group=self._store.worker_group,
            schedule=lambda: IntervalSchedule(seconds=10),
            lease=lambda: timedelta(seconds=45),
            run=self._start,
        )

    async def serve(self) -> None:
        runner: Final = ScheduledJobRunner(self.job())
        started: Final = time.monotonic()
        self._store.last_tick = started
        async with scheduler() as client:
            while True:
                await runner.tick(client)
                if time.monotonic() - started > 60 and not await asyncio.to_thread(self._store.ready):
                    raise RuntimeError("discovery scheduler stopped making progress")
                self._store.last_tick = time.monotonic()
                await asyncio.sleep(10)
