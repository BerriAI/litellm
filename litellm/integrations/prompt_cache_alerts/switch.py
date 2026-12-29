"""Keeps the prompt cache alert logger in the callback lists only while the alerts are switched on, so a gateway
with them off pays nothing per request. Each worker rereads the switch on an interval, since the setting is saved
in the database by whichever worker served the request.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Final

from litellm._logging import verbose_proxy_logger

RECHECK_INTERVAL: Final = timedelta(seconds=60)


class PromptCacheAlertSwitch:
    def __init__(
        self,
        enabled: Callable[[], Awaitable[bool]],
        add: Callable[[], None],
        remove: Callable[[], None],
    ) -> None:
        self._enabled: Final = enabled
        self._add: Final = add
        self._remove: Final = remove
        self._registered: bool = False

    async def sync(self) -> None:
        wanted: Final = await self._enabled()
        if wanted == self._registered:
            return
        if wanted:
            self._add()
        else:
            self._remove()
        self._registered = wanted

    def release(self) -> None:
        if self._registered:
            self._remove()
            self._registered = False

    async def watch(
        self,
        interval: timedelta = RECHECK_INTERVAL,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        while True:
            await sleep(interval.total_seconds())
            try:
                await self.sync()
            except Exception as error:  # noqa: BLE001  # a failed read keeps the last known state until the next check
                verbose_proxy_logger.warning("prompt cache alert switch not read (%s)", type(error).__name__)
