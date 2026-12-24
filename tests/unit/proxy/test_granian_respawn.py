import asyncio
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock

import pytest

from tests._wait_helpers import wait_until

from litellm.proxy.granian_respawn import (
    REPLACEMENT_ENV,
    STARTUP_REPORTS_ENV,
    process_is_running,
    report_worker_failed,
    report_worker_started,
    respawn_after_startup,
    serve_replacing_dead_workers,
    start_a_generation_of_replacements,
)


def _switch(on: threading.Event, off: threading.Event) -> Callable[[bool], None]:
    def turn(enabled: bool) -> None:
        (on if enabled else off).set()

    return turn


def _no_exit() -> bool:
    return False


def _not_shutting_down() -> bool:
    return False


def _shutting_down() -> bool:
    return True


def _only_other_processes_run(pid: int) -> bool:
    return pid != os.getpid()


def _fail_startup_within(seconds: float) -> None:
    asyncio.run(asyncio.wait_for(report_worker_failed(), timeout=seconds))


def test_respawn_turns_on_once_a_worker_started_while_the_others_still_start() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down):
        report_worker_started()
        assert on.wait(timeout=10)
    assert not off.is_set()
    assert REPLACEMENT_ENV not in os.environ


def test_respawn_stays_off_until_a_worker_started_and_the_reports_are_removed_after() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down):
        directory: Final = Path(os.environ[STARTUP_REPORTS_ENV])
        assert not on.wait(timeout=0.5)
    assert not directory.exists()
    assert STARTUP_REPORTS_ENV not in os.environ


def test_respawn_never_turns_on_once_a_worker_exited_before_any_worker_started() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), lambda: True, _not_shutting_down):
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_respawn_never_turns_on_after_a_worker_fails_before_any_worker_started() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down):
        _fail_startup_within(seconds=1.5)
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_a_replacement_that_fails_its_startup_turns_respawn_off_before_it_exits() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down):
        report_worker_started()
        assert on.wait(timeout=10)
        _fail_startup_within(seconds=1.5)
        assert off.is_set()


def test_a_replacement_that_exits_right_after_its_startup_turns_respawn_off() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(
        _switch(on, off), _no_exit, _not_shutting_down, worker_is_running=_only_other_processes_run
    ):
        report_worker_started()
        assert on.wait(timeout=10)
        report_worker_started()
        assert off.wait(timeout=10)


def test_a_worker_spawned_before_respawn_turned_on_that_exits_right_after_its_startup_leaves_respawn_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(
        _switch(on, off), _no_exit, _not_shutting_down, worker_is_running=_only_other_processes_run
    ):
        report_worker_started()
        assert on.wait(timeout=10)
        monkeypatch.delenv(REPLACEMENT_ENV)
        report_worker_started()
        monkeypatch.undo()
        assert not off.wait(timeout=0.5)


def test_a_replacement_that_exits_right_after_its_startup_while_granian_shuts_down_leaves_respawn_on() -> None:
    on, off, shutting_down = threading.Event(), threading.Event(), threading.Event()
    with respawn_after_startup(
        _switch(on, off), _no_exit, shutting_down.is_set, worker_is_running=_only_other_processes_run
    ):
        report_worker_started()
        assert on.wait(timeout=10)
        shutting_down.set()
        report_worker_started()
        assert not off.wait(timeout=0.5)


def test_respawn_never_turns_on_once_granian_is_shutting_down() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _shutting_down):
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_a_replacement_that_exits_more_than_5_5_s_after_its_startup_leaves_respawn_on() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(
        _switch(on, off),
        _no_exit,
        _not_shutting_down,
        worker_is_running=_only_other_processes_run,
        clock=lambda: time.monotonic_ns() + 6_000_000_000,
    ):
        report_worker_started()
        assert on.wait(timeout=10)
        report_worker_started()
        assert not off.wait(timeout=0.5)


def test_a_replacement_report_is_removed_once_it_is_older_than_5_5_s() -> None:
    on, off, scanned = threading.Event(), threading.Event(), threading.Event()

    def six_seconds_later() -> int:
        scanned.set()
        return time.monotonic_ns() + 6_000_000_000

    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down, clock=six_seconds_later):
        directory: Final = Path(os.environ[STARTUP_REPORTS_ENV])
        report_worker_started()
        assert on.wait(timeout=10)
        report_worker_started()
        scanned.clear()
        assert scanned.wait(timeout=10)
        scanned.clear()
        assert scanned.wait(timeout=10)
        assert not tuple(directory.glob("replaced-*"))
    assert not off.is_set()


def test_a_replacement_that_keeps_running_after_its_startup_leaves_respawn_on() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down):
        report_worker_started()
        assert on.wait(timeout=10)
        report_worker_started()
        assert not off.wait(timeout=0.5)


NO_SUCH_PID: Final = 2**22 + 1
DUMPING_CORE_STATUS: Final = b"Name:\tpython\nState:\tD (disk sleep)\nCoreDumping:\t1\nThreads:\t1\n"
NOT_DUMPING_STATUS: Final = b"Name:\tpython\nState:\tS (sleeping)\nCoreDumping:\t0\nThreads:\t4\n"


@pytest.mark.parametrize(
    ("pid", "running"),
    [
        pytest.param(os.getpid(), True, id="this-process"),
        pytest.param(1, True, id="init"),
        pytest.param(NO_SUCH_PID, False, id="no-such-pid"),
    ],
)
def test_process_is_running(pid: int, running: bool) -> None:
    assert process_is_running(pid) is running


@pytest.mark.parametrize(
    ("status", "running"),
    [
        pytest.param(DUMPING_CORE_STATUS, False, id="dumping-core"),
        pytest.param(NOT_DUMPING_STATUS, True, id="not-dumping"),
    ],
)
def test_a_process_dumping_core_counts_as_exited(tmp_path: Path, status: bytes, running: bool) -> None:
    (tmp_path / str(os.getpid())).mkdir()
    _ = (tmp_path / str(os.getpid()) / "status").write_bytes(status)
    assert process_is_running(os.getpid(), proc=tmp_path) is running


def test_a_process_with_no_proc_status_file_counts_as_running(tmp_path: Path) -> None:
    assert process_is_running(os.getpid(), proc=tmp_path)


def test_the_server_runs_without_respawn_when_the_host_has_no_temp_directory(tmp_path: Path) -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down, temp_root=str(tmp_path / "missing")):
        report_worker_started()
    assert not on.is_set()


def test_a_worker_recreates_the_reports_directory_once_it_was_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STARTUP_REPORTS_ENV, str(tmp_path / "removed"))
    report_worker_started()
    assert len(tuple((tmp_path / "removed").glob("started-*"))) == 1


def test_a_worker_whose_report_cannot_be_written_still_starts_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STARTUP_REPORTS_ENV, str(tmp_path / "missing" / "removed"))
    report_worker_started()
    _fail_startup_within(seconds=1)
    assert not (tmp_path / "missing").exists()


def test_a_replacement_that_fails_its_startup_after_the_reports_directory_was_removed_turns_respawn_off() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down):
        report_worker_started()
        assert on.wait(timeout=10)
        shutil.rmtree(os.environ[STARTUP_REPORTS_ENV])
        _fail_startup_within(seconds=1.5)
        assert off.is_set()


def test_a_replacement_that_a_reload_stopped_right_after_its_startup_leaves_respawn_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(
        _switch(on, off), _no_exit, _not_shutting_down, worker_is_running=_only_other_processes_run
    ):
        directory: Final = Path(os.environ[STARTUP_REPORTS_ENV])
        report_worker_started()
        assert on.wait(timeout=10)
        started_before_the_reload: Final = os.environ[REPLACEMENT_ENV]
        start_a_generation_of_replacements()
        monkeypatch.setenv(REPLACEMENT_ENV, started_before_the_reload)
        report_worker_started()
        monkeypatch.undo()
        wait_until(lambda: not tuple(directory.glob("replaced-*")), message="the stopped worker's report removed")
        assert not off.is_set()


def _starting_processes(workers: dict[int, int], count: int, slot: int = 0) -> None:
    for pid in range(count):
        workers[slot] = 1_000_000 + pid
        time.sleep(0.5)


def test_replacements_that_keep_exiting_before_they_report_a_startup_turn_respawn_off() -> None:
    on, off = threading.Event(), threading.Event()
    workers: Final[dict[int, int]] = {0: os.getpid()}
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down, worker_pids=lambda: dict(workers)):
        report_worker_started()
        assert on.wait(timeout=10)
        _starting_processes(workers, count=2)
        assert not off.is_set()
        _starting_processes(workers, count=3)
        assert off.wait(timeout=10)


def test_a_slot_left_empty_while_its_replacement_starts_keeps_its_count_of_unreported_startups() -> None:
    on, off = threading.Event(), threading.Event()
    workers: Final[dict[int, int]] = {0: os.getpid()}
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down, worker_pids=lambda: dict(workers)):
        report_worker_started()
        assert on.wait(timeout=10)
        for pid in range(1_000_000, 1_000_004):
            del workers[0]
            time.sleep(0.5)
            workers[0] = pid
            time.sleep(0.5)
        assert off.wait(timeout=10)


def test_a_replacement_that_reports_its_startup_after_one_exited_before_reporting_leaves_respawn_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on, off = threading.Event(), threading.Event()
    workers: Final[dict[int, int]] = {0: os.getpid()}
    with respawn_after_startup(
        _switch(on, off),
        _no_exit,
        _not_shutting_down,
        worker_is_running=lambda _pid: True,
        worker_pids=lambda: dict(workers),
    ):
        report_worker_started()
        assert on.wait(timeout=10)
        _starting_processes(workers, count=2)
        monkeypatch.setattr(os, "getpid", lambda: workers[0])
        report_worker_started()
        monkeypatch.undo()
        time.sleep(0.5)
        workers[0] = 2_000_000
        time.sleep(0.5)
        workers[0] = 2_000_001
        time.sleep(0.5)
        assert not off.is_set()


def test_workers_a_reload_replaced_before_they_reported_a_startup_leave_respawn_on() -> None:
    on, off = threading.Event(), threading.Event()
    workers: Final[dict[int, int]] = {0: os.getpid()}
    with respawn_after_startup(_switch(on, off), _no_exit, _not_shutting_down, worker_pids=lambda: dict(workers)):
        report_worker_started()
        assert on.wait(timeout=10)
        _starting_processes(workers, count=2)
        start_a_generation_of_replacements()
        time.sleep(0.5)
        workers[0] = 2_000_000
        time.sleep(0.5)
        workers[0] = 2_000_001
        time.sleep(0.5)
        assert not off.is_set()
        workers[0] = 2_000_002
        assert off.wait(timeout=10)


def test_a_reload_before_respawn_turned_on_starts_no_generation_of_replacements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(REPLACEMENT_ENV, raising=False)
    start_a_generation_of_replacements()
    assert REPLACEMENT_ENV not in os.environ


class _Server:
    def __init__(self, *interrupt_children: int) -> None:
        self.respawn_failed_workers: bool = False
        self.interrupt_children: Final = interrupt_children
        self.served: Final = threading.Event()
        self.replaced_after_start: threading.Event = threading.Event()
        self.respawn_on_after_a_failed_startup: threading.Event = threading.Event()
        self.reload_hooks: Final[list[Callable[[], object]]] = []

    def on_reload(self, hook: Callable[[], object]) -> Callable[[], object]:
        self.reload_hooks.append(hook)
        return hook

    def serve(self) -> None:
        self.served.set()
        report_worker_started()
        for _ in range(20):
            if self.respawn_failed_workers:
                self.replaced_after_start.set()
                break
            _ = self.replaced_after_start.wait(0.1)
        if not self.replaced_after_start.is_set():
            return
        _fail_startup_within(seconds=1.5)
        if self.respawn_failed_workers:
            self.respawn_on_after_a_failed_startup.set()


class _ServerWithoutExitedWorkers:
    def __init__(self) -> None:
        self.respawn_failed_workers: bool = False
        self.replaced: threading.Event = threading.Event()
        self.reload_hooks: Final[list[Callable[[], object]]] = []

    def on_reload(self, hook: Callable[[], object]) -> Callable[[], object]:
        self.reload_hooks.append(hook)
        return hook

    def serve(self) -> None:
        report_worker_started()
        for _ in range(20):
            if self.respawn_failed_workers:
                self.replaced.set()
                return
            _ = self.replaced.wait(0.1)


class _ServerWhoseReplacementExitsRightAfterItsStartup:
    def __init__(self, shuts_down: bool) -> None:
        self.respawn_failed_workers: bool = False
        self.interrupt_signal: bool = False
        self.shuts_down: Final = shuts_down
        self.respawn_on_after_the_replacement_exited: threading.Event = threading.Event()
        self.ticks: Final = threading.Event()
        self.reload_hooks: Final[list[Callable[[], object]]] = []

    def on_reload(self, hook: Callable[[], object]) -> Callable[[], object]:
        self.reload_hooks.append(hook)
        return hook

    def serve(self) -> None:
        report_worker_started()
        for _ in range(20):
            if self.respawn_failed_workers:
                break
            _ = self.ticks.wait(0.1)
        self.interrupt_signal = self.shuts_down
        report_worker_started()
        _ = self.ticks.wait(0.5)
        if self.respawn_failed_workers:
            self.respawn_on_after_the_replacement_exited.set()


@pytest.mark.parametrize(("shutting_down", "respawn_stays_on"), [(True, True), (False, False)])
def test_serve_ignores_a_replacement_that_exits_right_after_its_startup_only_while_granian_shuts_down(
    shutting_down: bool, respawn_stays_on: bool
) -> None:
    server: Final = _ServerWhoseReplacementExitsRightAfterItsStartup(shutting_down)
    serve_replacing_dead_workers(
        server, process_workers=True, start_reaper=MagicMock(), worker_is_running=_only_other_processes_run
    )
    assert server.respawn_on_after_the_replacement_exited.is_set() is respawn_stays_on


@pytest.mark.parametrize("process_workers", [True, False])
def test_serve_replaces_dead_workers_and_reaps_only_for_process_workers(
    process_workers: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    server: Final = _Server()
    reaper: Final = MagicMock()
    serve_replacing_dead_workers(server, process_workers=process_workers, start_reaper=reaper)
    assert server.served.is_set()
    assert server.replaced_after_start.is_set() is process_workers
    assert reaper.called is process_workers
    monkeypatch.setenv(REPLACEMENT_ENV, "before-the-reload")
    for reload in server.reload_hooks:
        _ = reload()
    assert (os.environ[REPLACEMENT_ENV] != "before-the-reload") is process_workers


def test_serve_on_windows_keeps_granian_stopping_on_the_first_worker_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "name", "nt")
    server: Final = _Server()
    reaper: Final = MagicMock()
    serve_replacing_dead_workers(server, process_workers=True, start_reaper=reaper)
    assert server.served.is_set()
    assert not server.replaced_after_start.is_set()
    assert not reaper.called


def test_serve_stops_replacing_once_a_replacement_fails_its_startup() -> None:
    server: Final = _Server()
    serve_replacing_dead_workers(server, process_workers=True, start_reaper=MagicMock())
    assert server.replaced_after_start.is_set()
    assert not server.respawn_on_after_a_failed_startup.is_set()


def test_serve_keeps_respawn_off_once_granian_saw_a_worker_exit() -> None:
    server: Final = _Server(0)
    serve_replacing_dead_workers(server, process_workers=True, start_reaper=MagicMock())
    assert not server.replaced_after_start.is_set()


def test_serve_replaces_dead_workers_on_a_granian_without_the_exited_workers_list() -> None:
    server: Final = _ServerWithoutExitedWorkers()
    serve_replacing_dead_workers(server, process_workers=True, start_reaper=MagicMock())
    assert server.replaced.is_set()
