from __future__ import annotations

import asyncio
import asyncio.events
import os
import queue
import threading
import time
from typing import Final

OUT: Final = os.environ.get("LAG_PROBE_OUT")
INTERVAL_S: Final = 0.02
BATCH: Final = 50


def write(path: str, lines: tuple[str, ...]) -> None:
    with open(path, "a") as f:
        f.writelines(lines)


def probe(loop: asyncio.AbstractEventLoop) -> None:
    path: Final = f"{OUT}.{os.getpid()}.{id(loop)}"
    landed: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()

    def record(sent_wall: float, sent: float) -> None:
        landed.put(f"{sent_wall:.6f} {time.perf_counter() - sent:.6f}\n")

    while not loop.is_closed():
        try:
            _ = loop.call_soon_threadsafe(record, time.time(), time.perf_counter())
        except RuntimeError:
            return
        time.sleep(INTERVAL_S)
        if landed.qsize() >= BATCH:
            write(path, tuple(landed.get_nowait() for _ in range(BATCH)))


def install() -> None:
    original: Final = asyncio.events._set_running_loop  # pyright: ignore[reportPrivateUsage]  # uvloop marks its loop running through it
    started: Final[set[int]] = set()  # mutable-ok: one probe per loop object the process starts

    def set_running_loop(loop: asyncio.AbstractEventLoop | None) -> None:
        original(loop)
        if loop is not None and id(loop) not in started:
            started.add(id(loop))
            threading.Thread(target=probe, args=(loop,), daemon=True, name="lag-probe").start()

    asyncio.events._set_running_loop = set_running_loop  # pyright: ignore[reportPrivateUsage]  # rebind-ok: wraps the hook before uvloop captures it
    asyncio._set_running_loop = set_running_loop  # pyright: ignore[reportAttributeAccessIssue]  # rebind-ok: uvloop reads it from the asyncio package


if OUT:
    install()
