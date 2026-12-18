import asyncio
from datetime import timedelta
from typing import Final

import pytest

from litellm.integrations.prompt_cache_alerts.switch import PromptCacheAlertSwitch


class _Callbacks:
    def __init__(self) -> None:
        self.enabled: bool = False
        self.readable: bool = True
        self.events: tuple[str, ...] = ()

    async def read(self) -> bool:
        if not self.readable:
            raise ConnectionError("database unavailable")
        return self.enabled

    def add(self) -> None:
        self.events = (*self.events, "added")

    def remove(self) -> None:
        self.events = (*self.events, "removed")

    def switch(self) -> PromptCacheAlertSwitch:
        return PromptCacheAlertSwitch(self.read, self.add, self.remove)


class _SteppedSleep:
    def __init__(self) -> None:
        self.waiting: Final = asyncio.Semaphore(0)
        self._tick: Final = asyncio.Semaphore(0)
        self.intervals: tuple[float, ...] = ()

    async def sleep(self, seconds: float) -> None:
        self.intervals = (*self.intervals, seconds)
        self.waiting.release()
        await self._tick.acquire()

    async def next_check(self) -> None:
        self._tick.release()
        await self.waiting.acquire()


@pytest.mark.asyncio
async def test_the_logger_is_registered_only_while_the_switch_is_on() -> None:
    callbacks: Final = _Callbacks()
    switch: Final = callbacks.switch()
    await switch.sync()
    assert callbacks.events == ()
    callbacks.enabled = True
    await switch.sync()
    await switch.sync()
    assert callbacks.events == ("added",)
    callbacks.enabled = False
    await switch.sync()
    await switch.sync()
    assert callbacks.events == ("added", "removed")


@pytest.mark.asyncio
async def test_release_removes_a_registered_logger_once() -> None:
    callbacks: Final = _Callbacks()
    switch: Final = callbacks.switch()
    switch.release()
    assert callbacks.events == ()
    callbacks.enabled = True
    await switch.sync()
    switch.release()
    switch.release()
    assert callbacks.events == ("added", "removed")


@pytest.mark.asyncio
async def test_the_watcher_picks_up_a_change_and_survives_an_unreadable_switch() -> None:
    callbacks: Final = _Callbacks()
    switch: Final = callbacks.switch()
    clock: Final = _SteppedSleep()
    watcher: Final = asyncio.create_task(switch.watch(timedelta(seconds=60), clock.sleep))
    try:
        await clock.waiting.acquire()
        callbacks.readable = False
        await clock.next_check()
        assert callbacks.events == ()
        callbacks.readable = True
        callbacks.enabled = True
        await clock.next_check()
        assert callbacks.events == ("added",)
        assert clock.intervals == (60.0, 60.0, 60.0)
    finally:
        watcher.cancel()
