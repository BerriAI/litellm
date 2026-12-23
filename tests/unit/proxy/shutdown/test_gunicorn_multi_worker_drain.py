import asyncio
import os
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.shutdown.gunicorn_multi_worker_drain import GunicornMultiWorkerDrain


def _coordinator(directory: Path, notified: asyncio.Event) -> GunicornMultiWorkerDrain:
    return GunicornMultiWorkerDrain(directory, os.getpid(), notified.set)


@pytest.mark.asyncio
async def test_request_returns_only_after_every_expected_worker_completes(tmp_path: Path) -> None:
    notified: Final = asyncio.Event()
    coordinator: Final = _coordinator(tmp_path, notified)
    drain: Final = asyncio.create_task(coordinator.request_and_wait(timeout=10, worker_pid=101, poll_interval=0))

    await notified.wait()
    coordinator.replace_expected((101, 202))
    coordinator.complete(101, 2)
    await asyncio.sleep(0)
    assert not drain.done()

    coordinator.complete(202, 3)
    assert await drain == 5


@pytest.mark.asyncio
async def test_request_uses_one_timeout_for_workers_that_do_not_complete(tmp_path: Path) -> None:
    notified: Final = asyncio.Event()
    coordinator: Final = _coordinator(tmp_path, notified)
    coordinator.replace_expected((101, 202))
    coordinator.complete(101, 4)

    drained: Final = await coordinator.request_and_wait(timeout=0, worker_pid=101, poll_interval=0)

    assert notified.is_set()
    assert drained == 4


def test_replacement_worker_is_added_to_the_active_drain(tmp_path: Path) -> None:
    notified: Final = asyncio.Event()
    coordinator: Final = _coordinator(tmp_path, notified)
    coordinator.replace_expected((101, 202))

    coordinator.add_expected(303)

    assert coordinator.expected() == frozenset((101, 202, 303))
