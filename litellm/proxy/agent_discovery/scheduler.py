import asyncio
import os
import sys
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Final
from uuid import UUID

import psycopg
from fastapi import FastAPI
from pydantic import TypeAdapter

from .contracts import Name, Provider
from .database import Store, Unavailable
from .scans import Claim, Expired, claim, finish, purge, renew
from .supervisor import Dispatch, Outcome, complete_cleanup, run

_ENV: Final = {
    "aws_agentcore": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"),
    "vertex_ai": ("GOOGLE_APPLICATION_CREDENTIALS",),
    "azure_foundry": ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_CLIENT_SECRET"),
}


def environment(store: Store, work: Claim) -> Mapping[str, str]:
    source: Final = work.record
    if store.identities.get(source.identity_ref) != source.provider:
        raise ValueError("Unknown identity")
    prefix: Final = f"LITELLM_DISCOVERY_{source.identity_ref.upper()}_"
    keys: Final = _ENV[source.provider]
    selected: Final = {name: os.environ[prefix + name] for name in keys if os.getenv(prefix + name)}
    if any(name not in selected for name in keys if name != "AWS_SESSION_TOKEN"):
        raise ValueError("Missing identity")
    return selected


async def monitor(store: Store, work: Claim, task: asyncio.Task[Outcome]) -> Outcome | None:
    try:
        while not task.done():
            done, _ = await asyncio.wait((task,), timeout=5)
            if not done and not await renew(store, work):
                break
    except (psycopg.errors.LockNotAvailable, asyncio.TimeoutError):
        if not task.done():
            raise
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return None if task.cancelled() else task.result()


async def attempt_scan(store: Store, work: Claim) -> Outcome | None:
    try:
        credentials: Final = environment(store, work)
    except ValueError:
        return Outcome("denied")
    dispatch: Final = Dispatch(lambda send: renew(store, work, send))
    try:
        if not await renew(store, work):
            return Outcome("internal")
        task: Final = asyncio.create_task(run(work.record.source(), credentials, dispatch))
        outcome: Final = await monitor(store, work, task)
    except asyncio.CancelledError:
        if dispatch.interrupted is not None:
            await _settle_on_shutdown(store, work, dispatch.interrupted)
        raise
    except (psycopg.Error, asyncio.TimeoutError, Unavailable, OSError):
        if dispatch.interrupted is None:
            raise
        return dispatch.interrupted
    if outcome is None:
        return dispatch.interrupted
    if outcome.receipt or dispatch.interrupted is None:
        return outcome
    # No provider call is outstanding. Keep the child's failure for the pause policy.
    if dispatch.interrupted.failure == "internal":
        return replace(outcome, receipt=True)
    return dispatch.interrupted


async def execute(store: Store, work: Claim) -> None:
    outcome: Final = await attempt_scan(store, work)
    if outcome is not None:
        try:
            await _settle(store, work, outcome)
        except asyncio.CancelledError:
            await _settle_on_shutdown(store, work, outcome)
            raise


async def _settle_on_shutdown(store: Store, work: Claim, outcome: Outcome) -> None:
    # A commit with a lost acknowledgement is safe to retry. Only the matching pending ID can settle.
    cleanup: Final = asyncio.wait_for(_settle(store, work, outcome, budget=10.0), timeout=10.0)
    await complete_cleanup(asyncio.create_task(cleanup), cancelling=True)


async def _settle(store: Store, work: Claim, outcome: Outcome, *, budget: float = 30.0) -> None:
    deadline: Final = asyncio.get_running_loop().time() + budget
    delay = 0.25  # rebind-ok: capped backoff within the settlement budget
    while True:
        try:
            await finish(
                store, work, agents=outcome.agents, failure=outcome.failure, wait=outcome.wait, receipt=outcome.receipt
            )
        except (psycopg.errors.LockNotAvailable, Expired, asyncio.TimeoutError):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, 1.0)
        else:
            return


async def schedule(store: Store) -> None:
    from litellm._logging import verbose_proxy_logger

    cleanup: Final = asyncio.Event()
    cleanup.set()
    loop: Final = asyncio.get_running_loop()
    while True:
        try:
            work = await claim(store)
            if work:
                await execute(store, work)
            if cleanup.is_set():
                await purge(store)
                cleanup.clear()
                loop.call_later(3600, cleanup.set)
            await asyncio.sleep(0 if work else 5)
        except Unavailable:
            await asyncio.sleep(10)
        except (psycopg.Error, OSError, asyncio.TimeoutError, ValueError, RuntimeError, LookupError) as error:
            verbose_proxy_logger.warning("Discovery unavailable (%s)", type(error).__name__)
            await asyncio.sleep(5)


def _connection(url: str) -> tuple[str, str | None]:
    if not hasattr(import_module("litellm_proxy_extras.migration_recovery"), "READY_DISCOVERY_INDEXES_SQL"):
        from litellm._logging import verbose_proxy_logger

        verbose_proxy_logger.error(
            "Discovery requires the matching litellm-proxy-extras package with discovery migrations"
        )
        raise ImportError("Missing discovery migrations")
    # Use the migration runner's libpq translation, including its TLS settings.
    extras: Final = import_module("litellm_proxy_extras.utils")
    manager: Final[object] = getattr(extras, "ProxyExtrasDBManager", None)
    strip: Final = TypeAdapter[Callable[[str], str]](Callable[[str], str]).validate_python(
        getattr(manager, "_strip_prisma_query_params", None)
    )
    schema: Final = TypeAdapter[Callable[[str], str | None]](Callable[[str], str | None]).validate_python(
        getattr(manager, "_prisma_schema_param", None)
    )
    return strip(url), schema(url)


@asynccontextmanager
async def lifespan(app: FastAPI, settings: Mapping[str, object]) -> AsyncGenerator[None, None]:
    try:
        installation: Final = UUID(str(settings.get("discovery_installation_id")))
        identities: Final = TypeAdapter(dict[Name, Provider]).validate_python(settings.get("discovery_identities"))
        dsn, schema = _connection(os.environ["DATABASE_URL"])
        if not identities or not dsn:
            raise ValueError("Missing discovery configuration")
        if sys.platform != "linux" or not os.access(Path("/proc/self/statm"), os.R_OK):
            raise ValueError("Missing discovery prerequisites")
    except (KeyError, ValueError, ImportError, AttributeError):
        yield
        return
    store: Final = Store(dsn, installation, asyncio.Semaphore(2), identities, schema)
    state: Final = app.state
    state.discovery = store
    task: Final = asyncio.create_task(schedule(store))
    try:
        yield
    finally:
        state.discovery = None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
