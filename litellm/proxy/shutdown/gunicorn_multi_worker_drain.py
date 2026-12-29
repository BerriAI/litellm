import asyncio
import os
import shutil
import signal
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final, Protocol

from gunicorn.arbiter import Arbiter


class GunicornApplication(Protocol):
    pass


def _signal_master(master_pid: int) -> None:
    os.kill(master_pid, signal.SIGUSR1)


def _atomic_write(path: Path, value: str) -> None:
    temporary: Final = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


@dataclass(frozen=True, slots=True)
class GunicornMultiWorkerDrain:
    directory: Path
    master_pid: int
    notify_master: Callable[[], None]

    @classmethod
    def create(cls) -> "GunicornMultiWorkerDrain":
        master_pid: Final = os.getpid()
        return cls(
            Path(tempfile.mkdtemp(prefix="litellm_gunicorn_drain_")),
            master_pid,
            partial(_signal_master, master_pid),
        )

    @property
    def _requested_path(self) -> Path:
        return self.directory / "requested"

    @property
    def _expected_path(self) -> Path:
        return self.directory / "expected"

    def close(self) -> None:
        if os.getpid() == self.master_pid:
            shutil.rmtree(self.directory, ignore_errors=True)

    def is_requested(self) -> bool:
        return self._requested_path.exists()

    def request(self, worker_pid: int) -> None:
        (self.directory / f"requester-{worker_pid}").touch(exist_ok=True)
        self._requested_path.touch(exist_ok=True)

    def is_requester(self, worker_pid: int) -> bool:
        return (self.directory / f"requester-{worker_pid}").exists()

    def replace_expected(self, worker_pids: Iterable[int]) -> None:
        _atomic_write(self._expected_path, "\n".join(str(pid) for pid in sorted(set(worker_pids))))

    def add_expected(self, worker_pid: int) -> None:
        self.replace_expected((*self.expected(), worker_pid))

    def expected(self) -> frozenset[int]:
        try:
            content: Final = self._expected_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return frozenset()
        return frozenset(int(line) for line in content.splitlines() if line)

    def complete(self, worker_pid: int, drained_requests: int) -> None:
        _atomic_write(self.directory / f"complete-{worker_pid}", str(drained_requests))

    def completed(self) -> dict[int, int]:
        return {
            int(path.name.removeprefix("complete-")): int(path.read_text(encoding="utf-8"))
            for path in self.directory.glob("complete-*")
        }

    async def request_and_wait(
        self,
        timeout: float,
        *,
        worker_pid: int | None = None,
        poll_interval: float = 0.1,
        clock: Callable[[], float] = time.monotonic,
    ) -> int:
        requester: Final = os.getpid() if worker_pid is None else worker_pid
        self.request(requester)
        self.notify_master()
        started: Final = clock()

        while True:
            expected: Final = self.expected()
            completed: Final = self.completed()
            if expected and expected.issubset(completed):
                return sum(completed[pid] for pid in expected)
            if clock() - started >= timeout:
                return sum(completed.get(pid, 0) for pid in expected)
            await asyncio.sleep(poll_interval)


class GracefulShutdownArbiter(Arbiter):
    def __init__(self, app: GunicornApplication, coordinator: GunicornMultiWorkerDrain) -> None:
        self._drain_coordinator: Final = coordinator
        super().__init__(app)

    def handle_usr1(self) -> None:
        if self._drain_coordinator.is_requested():
            self._drain_coordinator.replace_expected(self.WORKERS)
        super().handle_usr1()

    def spawn_worker(self) -> int | None:
        worker_pid: Final = super().spawn_worker()
        if worker_pid is not None and self._drain_coordinator.is_requested():
            self._drain_coordinator.add_expected(worker_pid)
        return worker_pid
