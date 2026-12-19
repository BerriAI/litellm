import asyncio
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.granian_respawn import (
    STARTUP_REPORTS_ENV,
    report_worker_failed,
    report_worker_started,
    respawn_after_startup,
)


def _switch(on: threading.Event, off: threading.Event) -> Callable[[bool], None]:
    def turn(enabled: bool) -> None:
        (on if enabled else off).set()

    return turn


def test_respawn_turns_on_once_every_worker_started() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 2, a_worker_exited=lambda: False):
        report_worker_started()
        report_worker_started()
        assert on.wait(timeout=10)
    assert not off.is_set()


def test_respawn_stays_off_while_a_worker_is_still_starting() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 2, a_worker_exited=lambda: False):
        directory: Final = Path(os.environ[STARTUP_REPORTS_ENV])
        report_worker_started()
        assert not on.wait(timeout=0.5)
    assert not directory.exists()
    assert STARTUP_REPORTS_ENV not in os.environ


def test_respawn_waits_for_the_worker_count_granian_settles_on() -> None:
    on, off = threading.Event(), threading.Event()
    settled: Final = threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 1 if settled.is_set() else 2, a_worker_exited=lambda: False):
        report_worker_started()
        assert not on.wait(timeout=0.5)
        settled.set()
        assert on.wait(timeout=10)


def test_a_replacement_that_fails_its_startup_turns_respawn_off_before_it_exits() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 1, a_worker_exited=lambda: False):
        report_worker_started()
        assert on.wait(timeout=10)
        asyncio.run(report_worker_failed())
        assert off.is_set()


def test_respawn_never_turns_on_after_a_worker_fails_while_the_others_start() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 2, a_worker_exited=lambda: False):
        report_worker_started()
        asyncio.run(report_worker_failed())
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_respawn_never_turns_on_once_a_worker_exited_before_every_worker_started() -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 2, a_worker_exited=lambda: True):
        report_worker_started()
        report_worker_started()
        assert not on.wait(timeout=0.5)


def test_the_server_runs_without_respawn_when_the_host_has_no_temp_directory(tmp_path: Path) -> None:
    on, off = threading.Event(), threading.Event()
    with respawn_after_startup(_switch(on, off), workers=lambda: 1, a_worker_exited=lambda: False, temp_root=str(tmp_path / "missing")):
        report_worker_started()
    assert not on.is_set()


def test_a_worker_reports_its_startup_after_the_reports_directory_was_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STARTUP_REPORTS_ENV, str(tmp_path / "removed"))
    report_worker_started()
    asyncio.run(asyncio.wait_for(report_worker_failed(), timeout=1))
    assert not (tmp_path / "removed").exists()
