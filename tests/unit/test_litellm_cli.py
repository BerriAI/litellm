import logging
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from filelock import FileLock

import litellm
from litellm.cli.main import _entry_points, cli, run_lite

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_PYPROJECT: Final = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _lite_missing_a_module() -> Callable[[], None]:
    raise ModuleNotFoundError("No module named 'litellm.proxy.client.cli.commands.auth'")


def _lite_whose_module_file_was_just_removed() -> Callable[[], None]:
    raise FileNotFoundError(2, "No such file or directory", "site-packages/litellm/constants.py")


def _hold_upgrade_lock(lock_path: Path, stop: threading.Event) -> tuple[threading.Thread, threading.Event]:
    held: Final = threading.Event()
    finished: Final = threading.Event()

    def hold() -> None:
        with FileLock(str(lock_path), timeout=0):
            held.set()
            stop.wait(30)
            finished.set()

    holder: Final = threading.Thread(target=hold)
    holder.start()
    assert held.wait(10)
    return holder, finished


@pytest.mark.parametrize("load", [_lite_missing_a_module, _lite_whose_module_file_was_just_removed])
def test_lite_started_mid_upgrade_waits_for_the_upgrade_and_runs_once_more(
    tmp_path: Path, load: Callable[[], Callable[[], None]]
):
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, finished = _hold_upgrade_lock(lock_path, stop)
    threading.Timer(0.5, stop.set).start()
    reruns: Final[list[bool]] = []

    def rerun() -> int:
        reruns.append(finished.is_set())
        return 3

    with pytest.raises(SystemExit) as exited:
        run_lite(load, lock_path=lock_path, may_rerun=True, rerun=rerun, timeout=30)
    holder.join()
    assert exited.value.code == 3
    assert reruns == [True]


def test_lite_started_while_an_upgrade_replaces_the_update_check_waits_and_runs_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delitem(sys.modules, "litellm.proxy.client.cli.main", raising=False)
    monkeypatch.setitem(sys.modules, "litellm.proxy.client.cli.commands.update", None)
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, finished = _hold_upgrade_lock(lock_path, stop)
    reruns: Final[list[bool]] = []

    def load_while_the_upgrade_runs() -> Callable[[], None]:
        try:
            return _entry_points()[0]
        finally:
            threading.Timer(0.5, stop.set).start()

    def rerun() -> int:
        reruns.append(finished.is_set())
        return 3

    with pytest.raises(SystemExit) as exited:
        run_lite(load_while_the_upgrade_runs, lock_path=lock_path, may_rerun=True, rerun=rerun, timeout=30)
    holder.join()
    assert exited.value.code == 3
    assert reruns == [True]


def test_an_import_error_with_no_upgrade_running_is_not_retried(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    with pytest.raises(ModuleNotFoundError):
        run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)
    lock_path.touch()
    with pytest.raises(ModuleNotFoundError):
        run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)


def test_an_upgrade_lock_lite_cannot_open_leaves_the_original_import_error(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    lock_path.mkdir()
    with pytest.raises(ModuleNotFoundError):
        run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)


class _BreakLockOnceLiteWaits(logging.Handler):
    def __init__(self, unusable_lock: Path, lock_path: Path, waiter: int):
        super().__init__(logging.DEBUG)
        self.unusable_lock: Final = unusable_lock
        self.lock_path: Final = lock_path
        self.waiter: Final = waiter
        self.broke: Final = threading.Event()

    def emit(self, record: logging.LogRecord) -> None:
        # filelock 4.3.2 logs "Lock ... not acquired ..., waiting N seconds" from the waiting thread before each
        # sleep of a blocking acquire, never from a timeout=0 try (filelock/_core/_acquire.py, 2026-12-18)
        if record.thread != self.waiter or "waiting" not in record.getMessage() or self.broke.is_set():
            return
        os.replace(self.unusable_lock, self.lock_path)
        self.broke.set()


def test_an_upgrade_lock_that_turns_unusable_while_lite_waits_leaves_the_original_import_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    lock_path: Final = tmp_path / "upgrade.lock"
    unusable_lock: Final = tmp_path / "unusable.lock"
    unusable_lock.symlink_to(tmp_path)
    stop: Final = threading.Event()
    holder, _ = _hold_upgrade_lock(lock_path, stop)
    caplog.set_level(logging.DEBUG, logger="filelock")
    break_lock: Final = _BreakLockOnceLiteWaits(unusable_lock, lock_path, threading.get_ident())
    logging.getLogger("filelock").addHandler(break_lock)
    try:
        with pytest.raises(ModuleNotFoundError):
            run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)
    finally:
        logging.getLogger("filelock").removeHandler(break_lock)
        stop.set()
        holder.join()
    assert break_lock.broke.is_set()


def test_a_command_that_fails_on_an_import_after_it_started_is_never_run_again(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, _ = _hold_upgrade_lock(lock_path, stop)
    threading.Timer(0.5, stop.set).start()
    reruns: Final[list[bool]] = []

    def rerun() -> int:
        reruns.append(True)
        return 0

    try:
        with pytest.raises(ModuleNotFoundError):
            run_lite(lambda: _lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=rerun, timeout=30)
    finally:
        stop.set()
        holder.join()
    assert reruns == []


def test_lite_that_already_ran_again_after_an_upgrade_never_runs_a_third_time(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, finished = _hold_upgrade_lock(lock_path, stop)
    try:
        with pytest.raises(ModuleNotFoundError):
            run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=False, rerun=lambda: 0, timeout=30)
        assert not finished.is_set()
    finally:
        stop.set()
        holder.join()


def test_lite_keeps_an_sdk_that_was_already_imported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setitem(sys.modules, "litellm", litellm)
    monkeypatch.setattr(litellm, "success_callback", ["kept"])
    monkeypatch.setattr(sys, "argv", ["lite", "--help"])

    with pytest.raises(SystemExit) as exited:
        cli()

    assert exited.value.code == 0
    assert "LiteLLM Proxy CLI - Manage your LiteLLM proxy server" in capsys.readouterr().out
    assert sys.modules["litellm"] is litellm
    assert litellm.success_callback == ["kept"]
