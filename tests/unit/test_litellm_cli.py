import os
import subprocess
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
UPGRADE_REPLACING_THE_UPDATE_MODULE: Final = """
import importlib.abc
import os
import sys
import threading
from pathlib import Path

from filelock import FileLock


class UpgradeReplacingTheUpdateModule(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "litellm.proxy.client.cli.commands.update":
            return None
        held = threading.Event()

        def upgrade():
            with FileLock(str(Path.home() / ".litellm" / "upgrade.lock")):
                held.set()
                threading.Event().wait(2)

        threading.Thread(target=upgrade).start()
        held.wait()
        raise ModuleNotFoundError(fullname)


if "LITE_RERUN_AFTER_UPGRADE" not in os.environ:
    sys.meta_path.insert(0, UpgradeReplacingTheUpdateModule())
"""


def _lite_missing_a_module() -> Callable[[], None]:
    raise ModuleNotFoundError("No module named 'litellm.proxy.client.cli.commands.auth'")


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


def test_lite_started_mid_upgrade_waits_for_the_upgrade_and_runs_once_more(tmp_path: Path):
    lock_path: Final = tmp_path / "upgrade.lock"
    stop: Final = threading.Event()
    holder, finished = _hold_upgrade_lock(lock_path, stop)
    threading.Timer(0.5, stop.set).start()
    reruns: Final[list[bool]] = []

    def rerun() -> int:
        reruns.append(finished.is_set())
        return 3

    with pytest.raises(SystemExit) as exited:
        run_lite(_lite_missing_a_module, lock_path=lock_path, may_rerun=True, rerun=rerun, timeout=30)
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


def test_the_deprecated_litellm_proxy_command_started_mid_upgrade_waits_for_the_upgrade_and_runs_once_more(
    tmp_path: Path,
):
    site: Final = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(UPGRADE_REPLACING_THE_UPDATE_MODULE)
    (tmp_path / ".litellm").mkdir()
    environ: Final = {name: value for name, value in os.environ.items() if name != "LITE_RERUN_AFTER_UPGRADE"}
    result: Final = subprocess.run(
        (sys.executable, "-P", "-c", "from litellm.cli.main import litellm_proxy_cli; litellm_proxy_cli()", "--help"),
        env={**environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PYTHONPATH": str(site), "CI": "true"},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "LiteLLM Proxy CLI - Manage your LiteLLM proxy server" in result.stdout
