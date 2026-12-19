import asyncio
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.proxy.granian_respawn import (
    STARTUP_REPORTS_ENV,
    process_is_running,
    report_worker_failed,
    report_worker_started,
    respawn_after_startup,
    serve_replacing_dead_workers,
)


def _switch(on: threading.Event, off: threading.Event) -> Callable[[bool], None]:
    def turn(enabled: bool) -> None:
        (on if enabled else off).set()

    return turn


def _no_exit() -> bool:
    return False


def _only_other_processes_run(pid: int) -> bool:
    return pid != os.getpid()


def _fail_startup_within(seconds: float) -> None:
    asyncio.run(asyncio.wait_for(report_worker_failed(), timeout=seconds))


def test_respawn_turns_on_once_a_worker_started_while_the_others_still_start() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1):
        report_worker_started()
        assert on.wait(timeout=10)
    assert not off.is_set()


def test_respawn_stays_off_until_a_worker_started_and_the_reports_are_removed_after() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1):
        directory: Final = Path(os.environ[STARTUP_REPORTS_ENV])
        assert not on.wait(timeout=0.5)
    assert not directory.exists()
    assert STARTUP_REPORTS_ENV not in os.environ


def test_respawn_never_turns_on_once_a_worker_exited_before_any_worker_started() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), lambda: True, 1):
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_respawn_never_turns_on_after_a_worker_fails_before_any_worker_started() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1):
        _fail_startup_within(seconds=1.5)
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_a_replacement_that_fails_its_startup_turns_respawn_off_before_it_exits() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1):
        report_worker_started()
        assert on.wait(timeout=10)
        _fail_startup_within(seconds=1.5)
        assert off.is_set()


def test_a_replacement_that_exits_right_after_its_startup_turns_respawn_off() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1, worker_is_running=_only_other_processes_run):
        report_worker_started()
        assert on.wait(timeout=10)
        report_worker_started()
        assert off.wait(timeout=10)


def test_a_worker_killed_right_after_the_first_startup_leaves_respawn_on() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1, worker_is_running=_only_other_processes_run):
        report_worker_started()
        assert on.wait(timeout=10)
        assert not off.wait(timeout=0.5)


def test_a_replacement_that_keeps_running_after_its_startup_leaves_respawn_on() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1):
        report_worker_started()
        assert on.wait(timeout=10)
        report_worker_started()
        assert not off.wait(timeout=0.5)


NO_SUCH_PID: Final = 2**22 + 1


@pytest.mark.parametrize(("pid", "running"), [(os.getpid(), True), (1, True), (NO_SUCH_PID, False)])
def test_process_is_running(pid: int, running: bool) -> None:
    assert process_is_running(pid) is running


def test_process_is_running_never_signals_a_windows_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "name", "nt")
    assert process_is_running(NO_SUCH_PID)


def test_the_server_runs_without_respawn_when_the_host_has_no_temp_directory(tmp_path: Path) -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), _no_exit, 1, temp_root=str(tmp_path / "missing")):
        report_worker_started()
    assert not on.is_set()


def test_a_worker_reports_its_startup_after_the_reports_directory_was_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STARTUP_REPORTS_ENV, str(tmp_path / "removed"))
    report_worker_started()
    _fail_startup_within(seconds=1)
    assert not (tmp_path / "removed").exists()


class _Server:
    def __init__(self, *interrupt_children: int) -> None:
        self.respawn_failed_workers: bool = False
        self.workers: int = 1
        self.interrupt_children: Final = interrupt_children
        self.replaced_after_start: threading.Event = threading.Event()
        self.respawn_on_after_a_failed_startup: threading.Event = threading.Event()

    def serve(self) -> None:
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
        self.workers: int = 1
        self.replaced: threading.Event = threading.Event()

    def serve(self) -> None:
        report_worker_started()
        for _ in range(20):
            if self.respawn_failed_workers:
                self.replaced.set()
                return
            _ = self.replaced.wait(0.1)


@pytest.mark.parametrize("process_workers", [True, False])
def test_serve_replaces_dead_workers_and_reaps_only_for_process_workers(process_workers: bool) -> None:
    server: Final = _Server()
    reaper: Final = MagicMock()
    serve_replacing_dead_workers(server, process_workers=process_workers, start_reaper=reaper)
    assert server.replaced_after_start.is_set()
    assert reaper.called is process_workers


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
