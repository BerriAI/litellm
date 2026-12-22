import asyncio
import math
import os
import sys
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from importlib import import_module
from typing import Final
from urllib.parse import parse_qsl, urlsplit
from uuid import UUID, uuid4

import psycopg
from fastapi import FastAPI
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger

from .contracts import Name, Provider
from .database import Store, Unavailable
from .scans import Claim, Expired, claim, finish, purge, renew
from .supervisor import Dispatch, Outcome, complete_cleanup, controls_available, run

if sys.version_info >= (3, 11):
    from asyncio import timeout, timeout_at
else:
    from async_timeout import timeout, timeout_at

_ENV: Final = {
    "aws_agentcore": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"),
    "vertex_ai": ("GOOGLE_APPLICATION_CREDENTIALS",),
    "azure_foundry": ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_CLIENT_SECRET"),
}


def environment(store: Store, work: Claim) -> Mapping[str, str]:
    source: Final = work.record.source
    if store.identities.get(source.identity_ref) != source.provider:
        raise ValueError("Unknown identity")
    # Shells cannot export a name that contains a hyphen.
    prefix: Final = f"LITELLM_DISCOVERY_{source.identity_ref.upper().replace('-', '_')}_"
    keys: Final = _ENV[source.provider]
    selected: Final = {name: os.environ[prefix + name] for name in keys if os.getenv(prefix + name)}
    if any(name not in selected for name in keys if name != "AWS_SESSION_TOKEN"):
        raise ValueError("Missing identity")
    return selected


async def monitor(store: Store, work: Claim, task: asyncio.Task[Outcome], renewed: float) -> Outcome | None:
    """Renew the claim while the task runs. `renewed` is when the last successful renewal started."""
    loop: Final = asyncio.get_running_loop()
    held = renewed  # rebind-ok: start of the last successful renewal
    try:
        while not task.done():
            # The claim lasts 30 seconds from some moment after the renewal started. Keep five to stop the child.
            safe_until: float = held + 25
            done, _ = await asyncio.wait((task,), timeout=min(5, safe_until - loop.time()))
            started = loop.time()
            try:
                async with timeout_at(safe_until):
                    if not done and not await renew(store, work):
                        break
                held = started
            except (psycopg.Error, asyncio.TimeoutError, Unavailable, OSError):
                # A failed renewal is not lost ownership. The claim outlives a short database outage.
                if not task.done() and loop.time() >= safe_until:
                    raise
    finally:
        task.cancel()
        await complete_cleanup(asyncio.gather(task, return_exceptions=True))
    return None if task.cancelled() else task.result()


async def attempt_scan(store: Store, work: Claim) -> Outcome | None:
    try:
        credentials: Final = environment(store, work)
    except ValueError:
        return Outcome("denied")
    dispatch: Final = Dispatch(lambda send: renew(store, work, send))
    started: Final = asyncio.get_running_loop().time()
    try:
        if not await renew(store, work):
            return Outcome("internal")
        task: Final = asyncio.create_task(run(work.record.source, credentials, dispatch))
        outcome: Final = await monitor(store, work, task, started)
    except asyncio.CancelledError:
        if dispatch.interrupted is not None:
            await _settle_on_shutdown(store, work, dispatch.interrupted)
        raise
    except (psycopg.Error, asyncio.TimeoutError, Unavailable, OSError):
        if dispatch.interrupted is None:
            raise
        return dispatch.interrupted
    return dispatch.interrupted or outcome


async def execute(store: Store, work: Claim) -> None:
    outcome: Final = await attempt_scan(store, work)
    if outcome is not None:
        try:
            await settle(store, work, outcome)
        except asyncio.CancelledError:
            await _settle_on_shutdown(store, work, outcome)
            raise


async def _settle_on_shutdown(store: Store, work: Claim, outcome: Outcome) -> None:
    # A commit with a lost acknowledgement is safe to retry. Only the matching pending ID can settle.
    await complete_cleanup(asyncio.create_task(settle(store, work, outcome, budget=10.0)), cancelling=True)


_RETRYABLE: Final = (
    psycopg.OperationalError,
    psycopg.errors.ReadOnlySqlTransaction,
    Unavailable,
    Expired,
    asyncio.TimeoutError,
)


async def settle(store: Store, work: Claim, outcome: Outcome, *, budget: float = math.inf) -> None:
    """Save the outcome. Without a budget, retry until it commits or the task is cancelled."""
    if outcome.agents is None:
        return await _finish(store, work, outcome, budget)
    try:
        await _finish(store, work, outcome, min(budget, 30.0) - 5)
    except (psycopg.Error, *_RETRYABLE) as error:
        # The provider answered, so a result that cannot be published must still release its quota.
        verbose_proxy_logger.warning("Discovery could not publish a scan (%s)", type(error).__name__)
        failure: Final = "internal" if isinstance(error, psycopg.Error) else "timeout"
        await _finish(store, work, Outcome(failure), budget if budget == math.inf else 5)


async def _finish(store: Store, work: Claim, outcome: Outcome, budget: float) -> None:
    loop: Final = asyncio.get_running_loop()
    deadline: Final = loop.time() + budget
    delay = 0.25  # rebind-ok: capped backoff within the settlement budget
    reported = -math.inf  # rebind-ok: time of the last warning, so a long outage logs once a minute
    while (remaining := deadline - loop.time()) > 0:
        try:
            async with timeout(remaining):
                await finish(
                    store,
                    work,
                    agents=outcome.agents,
                    failure=outcome.failure,
                    wait=outcome.wait,
                    receipt=outcome.receipt,
                )
        except _RETRYABLE as error:
            if loop.time() - reported >= 60:
                reported = loop.time()
                verbose_proxy_logger.warning("Discovery is retrying to save a scan (%s)", type(error).__name__)
            if (available := deadline - loop.time()) <= 0:
                raise
            await asyncio.sleep(min(delay, available))
            if loop.time() >= deadline:
                raise
            delay = min(delay * 2, 1.0)
        else:
            return
    raise asyncio.TimeoutError


async def schedule(store: Store, *, probe_interval: float = 60.0) -> None:
    while not await controls_available():
        verbose_proxy_logger.warning("Discovery cannot scan: it needs Linux, /proc and a Python child process")
        await asyncio.sleep(probe_interval)
    cleanup: Final = asyncio.Event()
    cleanup.set()
    loop: Final = asyncio.get_running_loop()
    scan_id = uuid4()  # rebind-ok: kept until a claim is acknowledged
    while True:
        try:
            work = await claim(store, scan_id)
            if work:
                scan_id = uuid4()
                await execute(store, work)
            if cleanup.is_set():
                await purge(store)
                cleanup.clear()
                loop.call_later(3600, cleanup.set)
            await asyncio.sleep(0 if work else 5)
        except Unavailable:
            await asyncio.sleep(10)
        except (Expired, psycopg.Error, OSError, asyncio.TimeoutError, ValueError, RuntimeError, LookupError) as error:
            verbose_proxy_logger.warning("Discovery unavailable (%s)", type(error).__name__)
            await asyncio.sleep(5)


def _connection() -> tuple[str, str | None]:
    url: Final = os.getenv("DATABASE_URL")
    if not url:
        raise Unavailable
    # Use the migration runner's libpq translation, including its TLS settings.
    extras: Final = import_module("litellm_proxy_extras.utils")
    manager: Final[object] = getattr(extras, "ProxyExtrasDBManager", None)
    strip: Final = TypeAdapter[Callable[[str], str]](Callable[[str], str]).validate_python(
        getattr(manager, "_strip_prisma_query_params", None)
    )
    schema: Final = TypeAdapter[Callable[[str], str | None]](Callable[[str], str | None]).validate_python(
        getattr(manager, "_prisma_schema_param", None)
    )
    dsn: Final = strip(url)
    prisma, libpq = (dict(parse_qsl(urlsplit(value).query)) for value in (url, dsn))
    unchecked: Final = prisma.get("sslmode") == "disable" or prisma.get("sslaccept") in (None, "accept_invalid_certs")
    checked: Final = "sslrootcert" in libpq and libpq.get("sslmode") == "verify-full"
    if "sslidentity" in prisma or not (unchecked or checked):
        # The translation dropped a client certificate or the server check. Refuse a weaker connection than Prisma's.
        raise Unavailable
    return dsn, schema(url) or "public"


@asynccontextmanager
async def lifespan(app: FastAPI, settings: Mapping[str, object]) -> AsyncGenerator[asyncio.Task[None] | None, None]:
    """Run discovery. Cancel the yielded task to start its cleanup before the app exits."""
    try:
        installation: Final = UUID(str(settings.get("discovery_installation_id")))
        identities: Final = TypeAdapter(dict[Name, Provider]).validate_python(settings.get("discovery_identities"))
        if not identities or not _connection()[0]:
            raise ValueError("Missing discovery configuration")
    except (Unavailable, ValueError, ImportError, AttributeError) as error:
        verbose_proxy_logger.warning(
            "Discovery is off. Check discovery_installation_id, discovery_identities and DATABASE_URL (%s)",
            type(error).__name__,
        )
        yield None
        return
    store: Final = Store(_connection, installation, asyncio.Semaphore(2), identities)
    state: Final = app.state
    state.discovery = store
    task: Final = asyncio.create_task(schedule(store))
    try:
        yield task
    finally:
        state.discovery = None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
