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
    watcher: Final = asyncio.create_task(switch.watch(timedelta(milliseconds=1)))
    try:
        callbacks.readable = False
        await asyncio.sleep(0.02)
        assert callbacks.events == ()
        callbacks.readable = True
        callbacks.enabled = True
        async with asyncio.timeout(2):
            while callbacks.events != ("added",):
                await asyncio.sleep(0.001)
    finally:
        watcher.cancel()
