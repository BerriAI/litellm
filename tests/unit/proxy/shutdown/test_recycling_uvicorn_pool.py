import os
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

from starlette.types import Receive, Scope, Send
from uvicorn import Config

from litellm.proxy.shutdown.recycling_uvicorn_pool import WORKER_STARTUP_SECONDS, RecyclingProcess

BOOT_SECONDS: Final = 120


async def idle_app(scope: Scope, receive: Receive, send: Send) -> None:
    return None


@contextmanager
def _worker(startup_seconds: float = WORKER_STARTUP_SECONDS) -> Iterator[RecyclingProcess]:
    config: Final = Config(idle_app, host="127.0.0.1", port=0, lifespan="off")
    with config.bind_socket() as shared_socket:
        worker: Final = RecyclingProcess(config, [shared_socket], startup_seconds)
        worker.start()
        try:
            yield worker
        finally:
            worker.kill()
            worker.join()


def _wait_until_serving(worker: RecyclingProcess) -> None:
    deadline: Final = time.monotonic() + BOOT_SECONDS
    while not worker.serving:
        assert worker.is_alive(timeout=0.01), "a worker that was still starting was reported dead"
        assert time.monotonic() < deadline, "the worker never started serving"
        time.sleep(0.05)


def _freeze(worker: RecyclingProcess) -> int:
    pid: Final = worker.pid
    assert pid is not None
    os.kill(pid, signal.SIGSTOP)
    os.waitpid(pid, os.WUNTRACED)
    return pid


def test_a_worker_slower_to_start_than_the_health_check_timeout_is_kept_until_it_serves() -> None:
    with _worker() as worker:
        _wait_until_serving(worker)
        assert worker.is_alive(timeout=BOOT_SECONDS)


def test_a_worker_that_never_answers_is_reported_dead_once_its_startup_time_is_used_up() -> None:
    with _worker(startup_seconds=0) as worker:
        _freeze(worker)
        assert not worker.is_alive(timeout=0.1)


def test_a_serving_worker_that_stops_answering_is_reported_dead_after_the_health_check_timeout() -> None:
    with _worker() as worker:
        _wait_until_serving(worker)
        _freeze(worker)
        assert not worker.is_alive(timeout=1)


def test_a_worker_killed_while_a_health_check_waits_on_it_is_noticed_without_waiting_out_the_timeout() -> None:
    with _worker() as worker:
        _wait_until_serving(worker)
        threading.Timer(1, os.kill, (_freeze(worker), signal.SIGKILL)).start()
        asked_at: Final = time.monotonic()
        assert not worker.is_alive(timeout=2 * BOOT_SECONDS)
        assert time.monotonic() - asked_at < BOOT_SECONDS
