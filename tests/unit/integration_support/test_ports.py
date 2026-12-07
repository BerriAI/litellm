from __future__ import annotations

import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Final

import pytest

from tests.integration._support.ports import allocate_port

SPAWNING_THREADS: Final = 4
ALLOCATIONS: Final = 400


def _spawn_until(started: Event, stop: Event) -> None:
    while not stop.is_set():
        subprocess.run(["true"], check=True)
        started.set()


def _listen_errno(port: int) -> int | None:
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind(("127.0.0.1", port))
            server.listen()
        except OSError as error:
            return error.errno
    return None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux lets reuse-address sockets share a bound port")
def test_allocated_ports_accept_a_listener_while_other_threads_spawn_processes() -> None:
    started: Final = Event()
    stop: Final = Event()
    with ThreadPoolExecutor(max_workers=SPAWNING_THREADS) as pool:
        spawners: Final = tuple(pool.submit(_spawn_until, started, stop) for _ in range(SPAWNING_THREADS))
        try:
            assert started.wait(timeout=10), "No spawning thread started a process"
            errnos: Final = tuple(_listen_errno(allocate_port()) for _ in range(ALLOCATIONS))
        finally:
            stop.set()
        for spawner in spawners:
            spawner.result()
    assert tuple(errno for errno in errnos if errno is not None) == ()
