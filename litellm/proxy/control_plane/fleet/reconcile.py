import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Final, TypeVar

from litellm.constants import CONTROL_PLANE_FLEET_CONCURRENCY, CONTROL_PLANE_FLEET_RECONCILE_SECONDS
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException
from litellm.proxy.control_plane.store.runtime import RuntimeConfig

_LOGGER: Final = logging.getLogger("litellm.control_plane.fleet")
_T = TypeVar("_T")


async def run_reconciliation(runtime: RuntimeConfig, *jobs: Callable[[asyncio.Semaphore], Awaitable[None]]) -> None:
    wake: Final = runtime.fleet_changed
    gate: Final = asyncio.Semaphore(CONTROL_PLANE_FLEET_CONCURRENCY)

    async def sweep(job: Callable[[asyncio.Semaphore], Awaitable[None]]) -> None:
        try:
            await job(gate)
        except ControlPlaneException as error:
            _LOGGER.warning("Fleet reconciliation sweep failed: %s", error.body.detail)
        except Exception:
            _LOGGER.warning("Fleet reconciliation sweep failed.", exc_info=True)

    while True:
        wake.clear()
        if runtime.ready:
            await asyncio.gather(*(sweep(job) for job in jobs))
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(wake.wait(), timeout=CONTROL_PLANE_FLEET_RECONCILE_SECONDS)


async def reconcile_targets(
    gate: asyncio.Semaphore, keys: tuple[_T, ...], reconcile: Callable[[_T], Awaitable[None]]
) -> None:
    async def reconcile_key(key: _T) -> None:
        try:
            async with gate:
                await reconcile(key)
        except ControlPlaneException as error:
            _LOGGER.warning("Fleet target reconciliation failed (%s): %s", type(key).__name__, error.body.detail)
        except Exception:
            _LOGGER.warning("Fleet target reconciliation failed (%s).", type(key).__name__, exc_info=True)

    await asyncio.gather(*(reconcile_key(key) for key in keys))
