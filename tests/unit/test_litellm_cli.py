import errno
import importlib.util
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, NoReturn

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


class _ActOnceLiteWaits(logging.Handler):
    def __init__(self, waiter: int, act: Callable[[], None]):
        super().__init__(logging.DEBUG)
        self.waiter: Final = waiter
        self.act: Final = act
        self.acted: Final = threading.Event()

    def emit(self, record: logging.LogRecord) -> None:
        # filelock 4.3.2 logs "Lock ... not acquired ..., waiting N seconds" from the waiting thread before each
        # sleep of a blocking acquire, never from a timeout=0 try (filelock/_core/_acquire.py, 2026-12-18)
        if record.thread != self.waiter or "waiting" not in record.getMessage() or self.acted.is_set():
            return
        self.act()
        self.acted.set()


@contextmanager
def _once_lite_waits(caplog: pytest.LogCaptureFixture, act: Callable[[], None]) -> Iterator[threading.Event]:
    caplog.set_level(logging.DEBUG, logger="filelock")
    handler: Final = _ActOnceLiteWaits(threading.get_ident(), act)
    logging.getLogger("filelock").addHandler(handler)
    try:
        yield handler.acted
    finally:
        logging.getLogger("filelock").removeHandler(handler)


@pytest.mark.parametrize("load", [_lite_missing_a_module, _lite_whose_module_file_was_just_removed])
def test_lite_started_mid_upgrade_waits_for_the_upgrade_and_runs_once_more(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, load: Callable[[], Callable[[], None]]
):
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, finished = _hold_upgrade_lock(lock_path, stop)
    reruns: Final[list[bool]] = []

    def rerun() -> int:
        reruns.append(finished.is_set())
        return 3

    try:
        with _once_lite_waits(caplog, stop.set), pytest.raises(SystemExit) as exited:
            run_lite(load, lock_path=lock_path, may_rerun=True, rerun=rerun, timeout=30)
    finally:
        stop.set()
        holder.join()
    assert exited.value.code == 3
    assert reruns == [True]


def test_lite_started_while_an_upgrade_replaces_the_update_check_waits_and_runs_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.delitem(sys.modules, "litellm.proxy.client.cli.main", raising=False)
    monkeypatch.setitem(sys.modules, "litellm.proxy.client.cli.commands.update", None)
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, finished = _hold_upgrade_lock(lock_path, stop)
    reruns: Final[list[bool]] = []

    def rerun() -> int:
        reruns.append(finished.is_set())
        return 3

    try:
        with _once_lite_waits(caplog, stop.set), pytest.raises(SystemExit) as exited:
            run_lite(lambda: _entry_points()[0], lock_path=lock_path, may_rerun=True, rerun=rerun, timeout=30)
    finally:
        stop.set()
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


@pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX only")
def test_an_import_error_on_a_folder_without_flock_is_raised_at_once_past_a_leftover_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import fcntl

    def flock(fd: int, operation: int) -> NoReturn:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))

    monkeypatch.setattr(fcntl, "flock", flock)
    lock_path: Final = tmp_path / "upgrade.lock"
    lock_path.touch()
    began: Final = time.monotonic()
    with pytest.raises(ModuleNotFoundError):
        run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)
    assert time.monotonic() - began < 10


def test_an_upgrade_lock_lite_cannot_open_leaves_the_original_import_error(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    lock_path.mkdir()
    with pytest.raises(ModuleNotFoundError):
        run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)


def test_an_upgrade_lock_that_turns_unusable_while_lite_waits_leaves_the_original_import_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    lock_path: Final = tmp_path / "upgrade.lock"
    unusable_lock: Final = tmp_path / "unusable.lock"
    unusable_lock.symlink_to(tmp_path)
    stop: Final = threading.Event()
    holder, _ = _hold_upgrade_lock(lock_path, stop)
    try:
        with _once_lite_waits(caplog, lambda: os.replace(unusable_lock, lock_path)) as broke:
            with pytest.raises(ModuleNotFoundError):
                run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=lambda: 0, timeout=30)
    finally:
        stop.set()
        holder.join()
    assert broke.is_set()


def test_a_command_that_fails_on_an_import_after_it_started_is_never_run_again(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, _ = _hold_upgrade_lock(lock_path, stop)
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


def _imports_write_bytecode(folder: Path) -> bool:
    module: Final = folder / "lite_bytecode_probe.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")
    spec: Final = importlib.util.spec_from_file_location("lite_bytecode_probe", module)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    return Path(importlib.util.cache_from_source(str(module))).exists()


def _child_imports_write_bytecode(folder: Path) -> bool:
    module: Final = folder / "lite_child_bytecode_probe.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")
    importer: Final = "import sys; sys.path.insert(0, sys.argv[1]); import lite_child_bytecode_probe"
    subprocess.run((sys.executable, "-P", "-c", importer, folder), check=True)
    return Path(importlib.util.cache_from_source(str(module))).exists()


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a test folder that root does not own")
@pytest.mark.parametrize(
    ("uid", "install", "writes_bytecode"),
    [
        (0, lambda home: home, False),
        (0, lambda home: home / "missing", False),
        (0, lambda home: Path("/"), True),
        (501, lambda home: home, True),
    ],
    ids=["root on a user's install", "root on an install it cannot read", "root on its own install", "the user"],
)
def test_root_running_another_users_lite_writes_no_bytecode_their_later_upgrades_cannot_remove(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    uid: int,
    install: Callable[[Path], Path],
    writes_bytecode: bool,
):
    monkeypatch.setattr(sys, "prefix", str(install(tmp_path)))
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "")
    monkeypatch.setattr(sys, "argv", ["lite", "--help"])

    with pytest.raises(SystemExit) as exited:
        cli()

    assert exited.value.code == 0
    assert _imports_write_bytecode(tmp_path) is writes_bytecode
    assert _child_imports_write_bytecode(tmp_path) is writes_bytecode
