import errno
import importlib.util
import os
import signal
import subprocess
import sys
import sysconfig
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event
from types import MappingProxyType
from typing import Final, NoReturn

import click
import pytest
from click.testing import CliRunner
from filelock import FileLock, Timeout

from litellm.cli.main import UPGRADE_LOCK
from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.commands.update import (
    CHECK_INTERVAL_SECONDS,
    MANUAL_UPGRADE_HINT,
    UpdateState,
    acquire_upgrade_lock,
    background_update,
    newest_release_uploaded_before,
    no_upgrade_meanwhile,
    notify_and_schedule_update,
    read_state,
    root_runs_another_users_lite,
    root_waits_on_the_users_upgrade_lock,
    run_quietly,
    schedule_update_check,
    spawn_background_update,
    update_state_path,
    upgrade_command,
    upgrade_lock,
    uv_tool_lock,
    write_state,
)

pytestmark: Final = pytest.mark.skipif(sys.platform == "win32", reason="lite only upgrades itself on macOS and Linux")
RUNS_AS_ROOT: Final = sys.platform != "win32" and os.geteuid() == 0
NOW: Final = 1_800_000_000.0
UNPINNED: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"] }]\n'
PINNED: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"], specifier = "==1.110.0" }]\n'
GIT: Final = '[tool]\nrequirements = [{ name = "litellm", git = "https://github.com/BerriAI/litellm.git?rev=main" }]\n'
EDITABLE: Final = '[tool]\nrequirements = [{ name = "litellm", editable = "/src/litellm" }]\n'
PROXY: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["proxy"] }]\n'
UV: Final = "/opt/uv/bin/uv"
UPGRADE: Final = (UV, "tool", "upgrade", "litellm")
NOW_UTC: Final = datetime.fromtimestamp(NOW, timezone.utc)
THREE_DAYS_BEFORE_NOW: Final = NOW_UTC - timedelta(days=3)
UPGRADE_TO_1_111_0: Final = (*UPGRADE, "--upgrade-package", "litellm==1.111.0")
NO_BYTECODE: Final[Mapping[str, str]] = MappingProxyType({"PYTHONDONTWRITEBYTECODE": "1"})


def _receipt_linking_lite_into(executable_dir: Path) -> str:
    lite: Final = executable_dir / "lite"
    return f'{UNPINNED}entrypoints = [{{ name = "lite", install-path = "{lite}", from = "litellm" }}]\n'


def _which_uv(name: str) -> str | None:
    return UV if name == "uv" else None


def _tool_env(tmp_path: Path, receipt: str | None) -> Path:
    if receipt is not None:
        (tmp_path / "uv-receipt.toml").write_text(receipt, encoding="utf-8")
    return tmp_path


def _launch(
    state_path: Path,
    *,
    subcommand: str | None = "claude",
    interactive: bool = True,
    ci: bool = False,
    receipt: str | None = UNPINNED,
    root_for_another_user: bool = False,
    environ: Mapping[str, str] = MappingProxyType({}),
    after_command: Callable[[Callable[[], None]], object] = lambda start: start(),
):
    spawned: Final[list[bool]] = []
    notices: Final[list[str]] = []
    notify_and_schedule_update(
        subcommand,
        interactive=interactive,
        environ={"CI": "true"} if ci else environ,
        after_command=after_command,
        now=NOW,
        state_path=state_path,
        prefix=_tool_env(state_path.parent, receipt),
        root_for_another_user=root_for_another_user,
        installed="1.110.0",
        which=_which_uv,
        spawn=lambda working_dir: spawned.append(True),
        notify=notices.append,
    )
    return len(spawned), notices


def _background(
    tmp_path: Path,
    *,
    receipt: str | None = UNPINNED,
    latest: str | None = "1.111.0",
    auto_update=True,
    proxy_running: Callable[[], bool] = lambda: False,
    environ: Mapping[str, str] = NO_BYTECODE,
    returncode: int = 0,
):
    ran: Final[list[tuple[str, ...]]] = []
    state_path: Final = tmp_path / "state" / "update_check.json"

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        ran.append(command)
        return returncode

    background_update(
        state_path=state_path,
        prefix=_tool_env(tmp_path, receipt),
        auto_update=auto_update,
        proxy_running=proxy_running,
        environ=environ,
        installed=lambda: "1.110.0",
        fetch_latest=lambda cutoff: latest,
        run=run,
        which=_which_uv,
        now=lambda: NOW_UTC,
    )
    return ran, read_state(state_path)


@pytest.mark.parametrize(
    "receipt",
    [
        None,
        "not = [toml",
        PINNED,
        GIT,
        EDITABLE,
        '[tool]\nrequirements = [{ name = "ruff" }]\n',
        '[tool]\nrequirements = [{ name = "litellm", extras = ["proxy"] }]\n',
        '[tool]\nrequirements = [{ name = "litellm", extras = ["cli", "proxy"] }]\n',
        '[tool]\nrequirements = [{ name = "litellm" }]\n',
    ],
)
def test_an_install_that_is_not_an_unpinned_uv_tool_is_never_upgraded(tmp_path: Path, receipt: str | None):
    assert upgrade_command(_tool_env(tmp_path, receipt), _which_uv) is None
    assert _background(tmp_path, receipt=receipt)[0] == []


def test_an_unpinned_uv_tool_without_uv_on_the_machine_is_not_upgraded(tmp_path: Path):
    assert upgrade_command(_tool_env(tmp_path, UNPINNED), lambda name: None) is None


@pytest.mark.parametrize(("platform", "expected"), [("linux", UPGRADE), ("darwin", UPGRADE), ("win32", None)])
def test_lite_never_upgrades_itself_on_windows(tmp_path: Path, platform: str, expected: tuple[str, ...] | None):
    assert upgrade_command(_tool_env(tmp_path, UNPINNED), _which_uv, platform=platform) == expected


def test_background_update_upgrades_an_unpinned_uv_tool_to_a_newer_release(tmp_path: Path):
    ran, state = _background(tmp_path)
    assert ran == [UPGRADE_TO_1_111_0]
    assert state.latest_version == "1.111.0"


def _installed_module(prefix: Path) -> Path:
    module: Final = Path(sysconfig.get_path("purelib", vars={"base": str(prefix)})) / "litellm" / "proxy_server.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    return module


def _bytecode_after_upgrade(tmp_path: Path, environ: Mapping[str, str]) -> bool:
    module: Final = _installed_module(tmp_path)
    ran, _state = _background(tmp_path, environ=environ)
    assert ran[0] == UPGRADE_TO_1_111_0
    for command in ran[1:]:
        subprocess.run(command, check=True)
    return Path(importlib.util.cache_from_source(str(module))).exists()


def test_the_upgrade_writes_the_bytecode_of_the_upgraded_files_before_any_proxy_boots_from_them(tmp_path: Path):
    assert _bytecode_after_upgrade(tmp_path, environ={}) is True


def test_the_upgrade_writes_no_bytecode_for_a_user_who_turned_bytecode_off(tmp_path: Path):
    assert _bytecode_after_upgrade(tmp_path, environ={"PYTHONDONTWRITEBYTECODE": "1"}) is False


def test_a_failed_upgrade_writes_no_bytecode(tmp_path: Path):
    assert _background(tmp_path, environ={}, returncode=1)[0] == [UPGRADE_TO_1_111_0]


def test_an_upgrade_step_that_outlives_its_time_limit_is_stopped_and_counts_as_failed():
    started: Final = time.monotonic()
    assert run_quietly((sys.executable, "-c", "import time; time.sleep(60)"), os.environ, timeout=0.5) != 0
    assert time.monotonic() - started < 30


STEP_WITH_A_WORKER: Final = """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", *sys.argv[1:]])
time.sleep(120)
"""
WORKER_HOLDING_A_LOCK: Final = """
import fcntl, pathlib, sys, time
held = open(sys.argv[1], "w")
fcntl.flock(held, fcntl.LOCK_EX)
pathlib.Path(sys.argv[2]).touch()
time.sleep(120)
"""


def _lock_of_a_worker_running_when_its_step_was_stopped(tmp_path: Path, timeout: float) -> Path | None:
    worker_lock: Final = tmp_path / f"worker_{timeout}.lock"
    worker_running: Final = tmp_path / f"worker_{timeout}.running"
    command: Final = (
        sys.executable,
        "-c",
        STEP_WITH_A_WORKER,
        WORKER_HOLDING_A_LOCK,
        str(worker_lock),
        str(worker_running),
    )
    assert run_quietly(command, os.environ, timeout=timeout) != 0
    return worker_lock if worker_running.exists() else None


def test_a_step_stopped_at_its_time_limit_leaves_none_of_its_workers_running(tmp_path: Path):
    worker_lock: Final = next(
        filter(None, (_lock_of_a_worker_running_when_its_step_was_stopped(tmp_path, timeout) for timeout in (3, 15, 60)))
    )
    with FileLock(str(worker_lock), timeout=30):
        pass


def test_the_background_upgrade_lets_uv_finish_however_long_it_takes(tmp_path: Path):
    finished: Final = tmp_path / "uv-finished"
    slow_uv: Final = tmp_path / "uv"
    slow_uv.write_text(f"#!/bin/sh\nsleep 2\ntouch '{finished}'\n", encoding="utf-8")
    slow_uv.chmod(0o755)
    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        proxy_running=lambda: False,
        environ={**NO_BYTECODE, "PATH": os.environ["PATH"]},
        installed=lambda: "1.110.0",
        fetch_latest=lambda cutoff: "1.111.0",
        which=lambda name: str(slow_uv) if name == "uv" else None,
        compile_timeout=0.5,
    )
    assert finished.exists()


@pytest.mark.parametrize("latest", ["1.110.0", "1.109.5", "not-a-version"])
def test_background_update_leaves_the_install_alone_without_a_newer_release(tmp_path: Path, latest: str):
    assert _background(tmp_path, latest=latest)[0] == []


def test_the_background_upgrade_installs_nothing_when_pypi_cannot_say_how_old_a_release_is(tmp_path: Path):
    ran, state = _background(tmp_path, latest=None)
    assert ran == []
    assert state.latest_version is None


def test_lite_waits_on_the_lock_the_background_upgrade_holds_while_uv_runs_and_the_bytecode_is_written(
    tmp_path: Path,
):
    home_lock: Final = tmp_path / UPGRADE_LOCK
    held_while_running: Final[list[bool]] = []

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        try:
            with FileLock(str(home_lock), timeout=0):
                held_while_running.append(False)
        except Timeout:
            held_while_running.append(True)
        return 0

    background_update(
        state_path=tmp_path / ".litellm" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        proxy_running=lambda: False,
        environ={},
        installed=lambda: "1.110.0",
        fetch_latest=lambda cutoff: "1.111.0",
        run=run,
        which=_which_uv,
    )
    assert held_while_running == [True, True]
    with FileLock(str(home_lock), timeout=0):
        pass


def test_no_upgrade_runs_while_a_lite_autoroute_proxy_runs_from_the_install(tmp_path: Path):
    ran, state = _background(tmp_path, proxy_running=lambda: True)
    assert ran == []
    assert state.latest_version == "1.111.0"


def test_the_upgrade_looks_for_an_autoroute_proxy_only_while_holding_the_lock_autoroute_start_waits_on(
    tmp_path: Path,
):
    held_while_checking: Final[list[bool]] = []

    def proxy_running() -> bool:
        try:
            with FileLock(str(tmp_path / "state" / "upgrade.lock"), timeout=0):
                held_while_checking.append(False)
        except Timeout:
            held_while_checking.append(True)
        return False

    ran, _state = _background(tmp_path, proxy_running=proxy_running)
    assert held_while_checking == [True]
    assert ran == [UPGRADE_TO_1_111_0]


def test_auto_update_turned_off_still_records_the_latest_release_but_does_not_upgrade(tmp_path: Path):
    ran, state = _background(tmp_path, auto_update=False)
    assert ran == []
    assert state.latest_version == "1.111.0"


def _a_folder_where_flock_fails_with(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    import fcntl

    def flock(fd: int, operation: int) -> NoReturn:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "flock", flock)


def test_a_launch_still_starts_on_a_folder_that_cannot_flock_the_daily_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _a_folder_where_flock_fails_with(monkeypatch, errno.ENOSYS)
    assert _launch(tmp_path / "update_check.json") == (0, [])


def test_first_interactive_launch_starts_one_check_and_the_next_waits_a_day(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    assert _launch(state_path) == (1, [])
    assert _launch(state_path) == (0, [])
    write_state(state_path, UpdateState(checked_at=NOW - CHECK_INTERVAL_SECONDS))
    assert _launch(state_path) == (1, [])


@pytest.mark.parametrize("subcommand", ["autoroute", "login"])
def test_lite_login_and_autoroute_start_the_daily_check_only_once_they_have_finished(tmp_path: Path, subcommand: str):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    once_finished: Final[list[Callable[[], None]]] = []
    spawned, notices = _launch(state_path, subcommand=subcommand, after_command=once_finished.append)
    assert (spawned, len(notices)) == (0, 1)
    assert _launch(state_path, subcommand=subcommand)[0] == 1


@pytest.mark.parametrize("value", ["true", "TRUE", " true "])
def test_the_proxys_release_check_switch_also_stops_lites_daily_check(tmp_path: Path, value: str):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    assert _launch(state_path, environ={"LITELLM_DISABLE_LATEST_RELEASE_CHECK": value}) == (0, [])
    assert _launch(state_path, environ={"LITELLM_DISABLE_LATEST_RELEASE_CHECK": "false"})[0] == 1


def test_each_install_in_one_home_folder_starts_its_own_daily_check(tmp_path: Path):
    pip_venv: Final = tmp_path / "venv"
    install_script_tool: Final = tmp_path / "tools" / "litellm"
    install_script_tool.mkdir(parents=True)
    _tool_env(install_script_tool, UNPINNED)
    spawned: Final[list[Path]] = []

    def launch(prefix: Path) -> int:
        before: Final = len(spawned)
        notify_and_schedule_update(
            "claude",
            interactive=True,
            environ={},
            now=NOW,
            state_path=update_state_path(prefix),
            prefix=prefix,
            root_for_another_user=False,
            installed="1.110.0",
            which=_which_uv,
            after_command=lambda start: start(),
            spawn=spawned.append,
            notify=lambda message: None,
        )
        return len(spawned) - before

    assert launch(pip_venv) == 1
    assert launch(install_script_tool) == 1
    assert launch(install_script_tool) == 0


def test_launches_at_the_same_moment_start_only_one_check(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    launches: Final = 8
    every_launch_read_the_stale_state: Final = Barrier(launches)
    spawned: Final[list[Path]] = []

    def launch(_: int) -> None:
        notify_and_schedule_update(
            "claude",
            interactive=True,
            environ={},
            now=NOW,
            state_path=state_path,
            prefix=tmp_path,
            root_for_another_user=False,
            installed="1.110.0",
            after_command=lambda start: start(),
            spawn=spawned.append,
            notify=lambda message: every_launch_read_the_stale_state.wait(timeout=30),
        )

    with ThreadPoolExecutor(launches) as pool:
        tuple(pool.map(launch, range(launches)))
    assert len(spawned) == 1


def test_a_known_newer_release_is_announced_on_every_interactive_launch(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    spawned, notices = _launch(state_path)
    assert spawned == 0
    assert notices == ["lite 1.111.0 is available (you have 1.110.0). Run `lite update` to upgrade."]


def test_an_install_lite_update_cannot_upgrade_is_told_how_to_upgrade_instead(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    notices: Final = _launch(state_path, receipt=None)[1]
    assert notices == [f"lite 1.111.0 is available (you have 1.110.0). {MANUAL_UPGRADE_HINT}."]
    assert "lite update" not in notices[0]


def test_a_uv_tool_with_other_extras_is_told_to_upgrade_with_uv_and_never_to_reinstall_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    notices: Final = _launch(state_path, receipt=PROXY)[1]
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    refusal: Final = CliRunner().invoke(cli, ["update"])
    assert len(notices) == 1
    assert refusal.exit_code == 1
    assert "`uv tool upgrade litellm`" in notices[0]
    assert "`uv tool upgrade litellm`" in refusal.output
    assert "'litellm[cli]'" not in notices[0] + refusal.output
    assert "install-cli.sh" not in refusal.output


def test_offline_mode_gets_no_notice_and_no_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    assert _launch(state_path) == (0, [])
    assert read_state(state_path).checked_at == 0


@pytest.mark.parametrize(
    "quiet",
    [
        {"interactive": False},
        {"ci": True},
        {"subcommand": "update"},
        {"receipt": PINNED},
        {"receipt": GIT},
        {"receipt": EDITABLE},
        {"receipt": '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"], specifier = ">=1.100" }]\n'},
        {"root_for_another_user": True},
    ],
)
def test_scripts_ci_lite_update_itself_pinned_installs_and_sudo_lite_get_no_notice_and_no_check(
    tmp_path: Path, quiet: dict[str, bool | str]
):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    assert _launch(state_path, **quiet) == (0, [])
    assert read_state(state_path).checked_at == 0


@pytest.mark.parametrize(
    ("environ", "receipt", "root_for_another_user", "expected"),
    [({}, UNPINNED, False, 1), ({"CI": "1"}, UNPINNED, False, 0), ({}, PINNED, False, 0), ({}, UNPINNED, True, 0)],
)
def test_a_launch_no_one_watches_starts_the_daily_check_unless_ci_pinned_or_sudo_lite(
    tmp_path: Path, environ: dict[str, str], receipt: str, root_for_another_user: bool, expected: int
):
    state_path: Final = tmp_path / "update_check.json"
    spawned: Final[list[Path]] = []
    for _ in range(2):
        schedule_update_check(
            environ=environ,
            now=NOW,
            state_path=state_path,
            prefix=_tool_env(tmp_path, receipt),
            root_for_another_user=root_for_another_user,
            spawn=spawned.append,
        )
    assert len(spawned) == expected
    assert read_state(state_path).checked_at == (NOW if expected else 0)


@pytest.mark.parametrize("closed_stream", ["stdin", "stderr"])
def test_lite_runs_when_started_with_its_stdin_or_stderr_closed(closed_stream: str, capsys: pytest.CaptureFixture[str]):
    terminal_parent, terminal = os.openpty()
    with open(terminal_parent, "rb"), open(terminal, encoding="utf-8") as tty, pytest.MonkeyPatch.context() as patched:
        patched.setattr(sys, "stdin", tty)
        patched.setattr(sys, closed_stream, None)
        cli.main(["config", "get"], standalone_mode=False)
    assert capsys.readouterr().out == "(no config set)\n"


FOUR_DAYS_AGO: Final = NOW_UTC - timedelta(days=4)
TWO_DAYS_AGO: Final = NOW_UTC - timedelta(days=2)


def _index(*files: tuple[str, datetime, bool | str]) -> Mapping[str, object]:
    return {
        "files": [
            {"filename": name, "upload-time": uploaded.isoformat(), "yanked": yanked}
            for name, uploaded, yanked in files
        ]
    }


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (_index(("litellm-1.111.0.tar.gz", FOUR_DAYS_AGO, False)), "1.111.0"),
        (
            _index(("litellm-1.111.0.tar.gz", FOUR_DAYS_AGO, False), ("litellm-1.111.1.tar.gz", TWO_DAYS_AGO, False)),
            "1.111.0",
        ),
        (
            _index(
                ("litellm-1.111.0.tar.gz", FOUR_DAYS_AGO, False),
                ("litellm-1.111.1.tar.gz", FOUR_DAYS_AGO, False),
                ("litellm-1.111.1-py3-none-any.whl", TWO_DAYS_AGO, False),
            ),
            "1.111.0",
        ),
        (
            _index(("litellm-1.111.0.tar.gz", FOUR_DAYS_AGO, False), ("litellm-1.111.1.tar.gz", FOUR_DAYS_AGO, "bad")),
            "1.111.0",
        ),
        (
            _index(("litellm-1.111.0.tar.gz", FOUR_DAYS_AGO, False), ("litellm-1.112.0rc1.tar.gz", FOUR_DAYS_AGO, False)),
            "1.111.0",
        ),
        (
            _index(("litellm-1.110.9.tar.gz", FOUR_DAYS_AGO, False), ("litellm-1.110.10.tar.gz", FOUR_DAYS_AGO, False)),
            "1.110.10",
        ),
        (_index(("litellm-1.111.1.tar.gz", TWO_DAYS_AGO, False), ("litellm.exe", FOUR_DAYS_AGO, False)), None),
        ({"message": "Not Found"}, None),
    ],
)
def test_lite_only_takes_a_stable_unyanked_release_once_all_its_files_are_three_days_on_pypi(
    index: Mapping[str, object], expected: str | None
):
    assert newest_release_uploaded_before(index, _index(), THREE_DAYS_BEFORE_NOW) == expected


RUNTIME_LINUX_WHEEL: Final = "litellm_runtime-1.117.0-cp310-abi3-manylinux_2_17_x86_64.whl"
RUNTIME_MAC_WHEEL: Final = "litellm_runtime-1.117.0-cp310-abi3-macosx_11_0_arm64.whl"


@pytest.mark.parametrize(
    ("runtime_index", "expected"),
    [
        (_index((RUNTIME_LINUX_WHEEL, FOUR_DAYS_AGO, False)), "1.117.0"),
        (_index((RUNTIME_LINUX_WHEEL, FOUR_DAYS_AGO, False), (RUNTIME_MAC_WHEEL, TWO_DAYS_AGO, False)), "1.116.0"),
        (_index((RUNTIME_LINUX_WHEEL, FOUR_DAYS_AGO, "bad")), "1.116.0"),
        ({"message": "Not Found"}, None),
    ],
)
def test_lite_waits_three_days_on_every_file_of_the_litellm_runtime_release_it_would_install(
    runtime_index: Mapping[str, object], expected: str | None
):
    index: Final = _index(
        ("litellm-1.116.0.tar.gz", FOUR_DAYS_AGO, False), ("litellm-1.117.0-py3-none-any.whl", FOUR_DAYS_AGO, False)
    )
    assert newest_release_uploaded_before(index, runtime_index, THREE_DAYS_BEFORE_NOW) == expected


def test_the_background_upgrade_installs_exactly_the_newest_release_three_days_on_pypi(tmp_path: Path):
    asked: Final[list[datetime]] = []
    ran: Final[list[tuple[str, ...]]] = []

    def newest_release(cutoff: datetime) -> str:
        asked.append(cutoff)
        return "1.111.0"

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        ran.append(command)
        return 0

    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        proxy_running=lambda: False,
        environ=NO_BYTECODE,
        installed=lambda: "1.110.0",
        fetch_latest=newest_release,
        run=run,
        which=_which_uv,
        now=lambda: NOW_UTC,
    )
    assert asked == [THREE_DAYS_BEFORE_NOW]
    assert ran == [UPGRADE_TO_1_111_0]


def test_the_background_upgrade_never_moves_back_an_install_that_lite_update_upgraded_while_it_waited(tmp_path: Path):
    installed_before_and_after_the_wait: Final = iter(("1.110.0", "1.112.0"))
    ran: Final[list[tuple[str, ...]]] = []

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        ran.append(command)
        return 0

    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        proxy_running=lambda: False,
        environ=NO_BYTECODE,
        installed=lambda: next(installed_before_and_after_the_wait),
        fetch_latest=lambda cutoff: "1.111.0",
        run=run,
        which=_which_uv,
        now=lambda: NOW_UTC,
    )
    assert ran == []


def _background_while_uv_holds_the_tool_folder(tmp_path: Path, uv_run: Callable[[list[str]], bool]) -> list[tuple[str, ...]]:
    installed_now: Final = ["1.110.0"]
    ran: Final[list[tuple[str, ...]]] = []

    @contextmanager
    def tool_lock(prefix: Path) -> Iterator[bool]:
        yield uv_run(installed_now)

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        ran.append(command)
        return 0

    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        proxy_running=lambda: False,
        environ=NO_BYTECODE,
        installed=lambda: installed_now[0],
        fetch_latest=lambda cutoff: "1.111.0",
        run=run,
        which=_which_uv,
        now=lambda: NOW_UTC,
        tool_lock=tool_lock,
    )
    return ran


def _users_uv_upgrade_finishes_on_1_112_0(installed_now: list[str]) -> bool:
    installed_now[0] = "1.112.0"
    return True


def _users_uv_upgrade_outlives_the_wait(installed_now: list[str]) -> bool:
    return False


@pytest.mark.parametrize("uv_run", [_users_uv_upgrade_finishes_on_1_112_0, _users_uv_upgrade_outlives_the_wait])
def test_the_background_upgrade_waits_for_the_users_own_uv_run_and_never_moves_its_install_back(
    tmp_path: Path, uv_run: Callable[[list[str]], bool]
):
    assert _background_while_uv_holds_the_tool_folder(tmp_path, uv_run) == []


def test_the_background_upgrade_still_upgrades_once_a_uv_run_on_the_tool_folder_leaves_it_behind(tmp_path: Path):
    assert _background_while_uv_holds_the_tool_folder(tmp_path, lambda installed_now: True) == [UPGRADE_TO_1_111_0]


def test_the_background_upgrade_starts_uv_as_soon_as_uvs_lock_frees_with_its_own_checks_done_before(tmp_path: Path):
    events: Final[list[str]] = []

    @contextmanager
    def tool_lock(prefix: Path) -> Iterator[bool]:
        events.append("uv's lock taken")
        yield True
        events.append("uv's lock released")

    def proxy_running() -> bool:
        events.append("autoroute proxy checked")
        return False

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        events.append("uv started")
        return 1

    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tmp_path, UNPINNED),
        auto_update=True,
        proxy_running=proxy_running,
        environ=NO_BYTECODE,
        installed=lambda: "1.110.0",
        fetch_latest=lambda cutoff: "1.111.0",
        run=run,
        which=_which_uv,
        now=lambda: NOW_UTC,
        tool_lock=tool_lock,
    )
    assert events == ["autoroute proxy checked", "uv's lock taken", "uv's lock released", "uv started"]


def _tool_folder_with_uvs_lock(tmp_path: Path) -> Path:
    install: Final = tmp_path / "tools" / "litellm"
    install.mkdir(parents=True)
    lock_file: Final = install.parent / ".lock"
    lock_file.touch()
    lock_file.chmod(0o666)
    return install


def test_lite_waits_while_uv_holds_its_tool_folder_lock(tmp_path: Path):
    import fcntl

    install: Final = _tool_folder_with_uvs_lock(tmp_path)
    with open(install.parent / ".lock", "rb") as held_by_uv:
        fcntl.flock(held_by_uv, fcntl.LOCK_EX)
        with uv_tool_lock(install, timeout=0) as idle:
            assert idle is False
    with uv_tool_lock(install, timeout=0) as idle:
        assert idle is True


def test_lite_leaves_uvs_tool_folder_lock_as_uv_made_it(tmp_path: Path):
    install: Final = _tool_folder_with_uvs_lock(tmp_path)
    with uv_tool_lock(install, timeout=0):
        pass
    assert (install.parent / ".lock").stat().st_mode & 0o777 == 0o666


def test_lite_never_creates_uvs_tool_folder_lock(tmp_path: Path):
    install: Final = tmp_path / "tools" / "litellm"
    install.mkdir(parents=True)
    with uv_tool_lock(install, timeout=0) as idle:
        assert idle is True
    assert not (install.parent / ".lock").exists()


@pytest.mark.parametrize("state_dir", ["local", "LOCAL_ABSOLUTE"])
def test_the_background_updater_keeps_the_folder_lite_local_records_its_proxies_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state_dir: str
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITELLM_LOCAL_STATE_DIR", str(tmp_path / "local") if state_dir == "LOCAL_ABSOLUTE" else state_dir)
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
    environments: Final[list[Mapping[str, str]]] = []

    def popen(command: tuple[str, ...], **kwargs: Mapping[str, str]) -> None:
        environments.append(kwargs["env"])

    spawn_background_update(tmp_path / "elsewhere", popen=popen)
    assert environments[0]["LITELLM_LOCAL_STATE_DIR"] == str((tmp_path / "local").resolve())
    assert "LITELLM_PROXY_API_KEY" not in environments[0]


def test_a_proxy_start_goes_on_without_the_upgrade_lock_where_lite_cannot_take_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".litellm" / "upgrade.lock").mkdir(parents=True)
    started: Final[list[bool]] = []
    with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: False):
        started.append(True)
    assert started == [True]


def test_a_proxy_start_by_root_for_another_user_leaves_no_root_owned_upgrade_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    started: Final[list[bool]] = []
    with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: True):
        started.append(True)
    assert started == [True]
    assert not (tmp_path / ".litellm").exists()


def test_a_proxy_start_by_root_for_another_user_still_waits_out_that_users_running_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    lock_file: Final = tmp_path / ".litellm" / "upgrade.lock"
    lock_file.parent.mkdir(mode=0o700)
    with FileLock(str(lock_file)):
        with pytest.raises(click.ClickException, match="still going"):
            with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: True, timeout=0):
                pytest.fail("the proxy started while the user's upgrade held the lock")


class _LockOnAFolderWithoutFlock(FileLock):
    def acquire(self, timeout: float | None = None, poll_interval: float = 0.05, **kwargs: object) -> NoReturn:
        raise NotImplementedError("FileSystem does not appear to support flock")


def test_a_proxy_start_goes_on_without_the_upgrade_lock_on_a_folder_that_cannot_flock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    started: Final[list[bool]] = []
    with no_upgrade_meanwhile(
        "Waiting",
        root_for_another_user=lambda: False,
        make_lock=lambda state_dir, timeout: _LockOnAFolderWithoutFlock(str(tmp_path / "upgrade.lock")),
    ):
        started.append(True)
    assert started == [True]


def test_lite_update_goes_on_without_the_upgrade_lock_on_a_folder_that_cannot_flock(tmp_path: Path):
    upgraded: Final[list[bool]] = []
    acquire_upgrade_lock(_LockOnAFolderWithoutFlock(str(tmp_path / "upgrade.lock")), "Waiting")
    upgraded.append(True)
    assert upgraded == [True]


def _lock_failing_with(lock_file: Path, code: int) -> FileLock:
    class _LockFailingWith(FileLock):
        def acquire(self, timeout: float | None = None, poll_interval: float = 0.05, **kwargs: object) -> NoReturn:
            raise OSError(code, os.strerror(code))

    return _LockFailingWith(str(lock_file))


@pytest.mark.parametrize(
    "code", sorted({errno.ENOSYS, errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOTSUP}), ids=errno.errorcode.get
)
def test_lite_update_goes_on_where_flock_is_unsupported(tmp_path: Path, code: int):
    upgraded: Final[list[bool]] = []
    acquire_upgrade_lock(_lock_failing_with(tmp_path / "upgrade.lock", code), "Waiting")
    upgraded.append(True)
    assert upgraded == [True]


def test_lite_update_points_at_a_lock_file_it_cannot_open(tmp_path: Path):
    with pytest.raises(click.ClickException, match="sudo rm"):
        acquire_upgrade_lock(_lock_failing_with(tmp_path / "upgrade.lock", errno.EACCES), "Waiting")


def test_a_lock_file_left_on_a_folder_without_flock_never_makes_lite_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".litellm").mkdir(mode=0o700)
    (tmp_path / ".litellm" / "upgrade.lock").touch(mode=0o600)
    _a_folder_where_flock_fails_with(monkeypatch, errno.ENOSYS)
    started: Final[list[str]] = []
    with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: False, timeout=1):
        started.append("proxy")
    acquire_upgrade_lock(upgrade_lock(tmp_path / ".litellm", timeout=1), "Waiting")
    started.append("lite update")
    assert started == ["proxy", "lite update"]


def test_a_proxy_start_by_root_for_another_user_leaves_their_lite_folder_and_lock_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    folder: Final = tmp_path / ".litellm"
    folder.mkdir(mode=0o755)
    folder.chmod(0o755)
    (folder / "upgrade.lock").write_text("theirs\n", encoding="utf-8")
    (folder / "upgrade.lock").chmod(0o644)
    with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: True, timeout=0):
        pass
    assert folder.stat().st_mode & 0o777 == 0o755
    assert (folder / "upgrade.lock").stat().st_mode & 0o777 == 0o644
    assert (folder / "upgrade.lock").read_text(encoding="utf-8") == "theirs\n"


def test_a_proxy_start_by_root_never_locks_what_a_link_in_the_users_folder_points_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import fcntl

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    elsewhere: Final = tmp_path / "elsewhere"
    elsewhere.write_text("keep\n", encoding="utf-8")
    elsewhere.chmod(0o644)
    (tmp_path / "home" / ".litellm").mkdir(parents=True, mode=0o700)
    (tmp_path / "home" / ".litellm" / "upgrade.lock").symlink_to(elsewhere)
    started: Final[list[bool]] = []
    with open(elsewhere, "rb") as held_elsewhere:
        fcntl.flock(held_elsewhere, fcntl.LOCK_EX)
        with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: True, timeout=0):
            started.append(True)
    assert started == [True]
    assert elsewhere.read_text(encoding="utf-8") == "keep\n"
    assert elsewhere.stat().st_mode & 0o777 == 0o644


def test_a_proxy_start_by_root_for_another_user_creates_no_upgrade_lock_in_their_existing_lite_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".litellm").mkdir(mode=0o700)
    with no_upgrade_meanwhile("Waiting", root_for_another_user=lambda: True, timeout=0):
        pass
    assert list((tmp_path / ".litellm").iterdir()) == []


def _users_lock(home: Path, content: str) -> Path:
    lock_file: Final = home / ".litellm" / "upgrade.lock"
    lock_file.parent.mkdir(mode=0o700)
    lock_file.write_text(content, encoding="utf-8")
    return lock_file


def test_root_waits_like_the_users_own_lite_where_flock_reports_their_lock_held_with_eacces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    _users_lock(tmp_path, "")
    _a_folder_where_flock_fails_with(monkeypatch, errno.EACCES)
    with pytest.raises(click.ClickException, match="still going"):
        with root_waits_on_the_users_upgrade_lock("Waiting", timeout=0):
            pytest.fail("root's proxy started while the user's upgrade held the lock")


@pytest.mark.parametrize("content", ["", "left by an earlier lite\n"], ids=["empty", "with content"])
def test_root_goes_on_where_the_users_lock_cannot_be_locked_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str
):
    monkeypatch.setenv("HOME", str(tmp_path))
    _users_lock(tmp_path, content)
    _a_folder_where_flock_fails_with(monkeypatch, errno.ENOSYS)
    started: Final[list[bool]] = []
    with root_waits_on_the_users_upgrade_lock("Waiting", timeout=0):
        started.append(True)
    assert started == [True]


def test_the_background_upgrade_goes_on_at_once_where_uvs_folder_lock_fails_with_eacces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    install: Final = _tool_folder_with_uvs_lock(tmp_path)
    _a_folder_where_flock_fails_with(monkeypatch, errno.EACCES)
    with uv_tool_lock(install, timeout=30) as idle:
        assert idle is True


def test_lite_update_takes_the_newest_release_at_once_with_no_age_limit_or_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    arguments: Final = tmp_path / "arguments"
    uv: Final = tmp_path / ".local" / "bin" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text(f'#!/bin/sh\necho "$@" > {arguments}\n', encoding="utf-8")
    uv.chmod(0o755)
    monkeypatch.setattr("sys.prefix", str(_tool_env(tmp_path, UNPINNED)))
    (tmp_path / ".litellm").mkdir(mode=0o700)
    result: Final = CliRunner().invoke(cli, ["update"], env={"HOME": str(tmp_path), "PATH": str(tmp_path / "empty")})
    assert result.exit_code == 0, result.output
    assert arguments.read_text() == "tool upgrade litellm\n"


def test_lite_update_refuses_to_touch_an_install_it_does_not_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    result: Final = CliRunner().invoke(cli, ["update"])
    assert result.exit_code == 1
    assert "pip install --upgrade 'litellm[cli]'" in result.output


def test_lite_update_explains_an_upgrade_lock_it_cannot_open_and_never_upgrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    upgrades: Final = tmp_path / "upgrades"
    uv: Final = tmp_path / ".local" / "bin" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text(f"#!/bin/sh\necho ran >> {upgrades}\n", encoding="utf-8")
    uv.chmod(0o755)
    lock_path: Final = tmp_path / ".litellm" / "upgrade.lock"
    lock_path.mkdir(parents=True)
    monkeypatch.setattr("sys.prefix", str(_tool_env(tmp_path, UNPINNED)))
    result: Final = CliRunner().invoke(cli, ["update"], env={"HOME": str(tmp_path), "PATH": str(tmp_path / "empty")})
    assert result.exit_code == 1
    assert str(lock_path) in result.output
    assert not upgrades.exists()


def test_lite_update_says_it_is_waiting_for_an_upgrade_already_running_and_upgrades_once_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    upgrades: Final = _uv_in_home_recording_upgrades(tmp_path)
    monkeypatch.setattr("sys.prefix", str(_tool_env(tmp_path, UNPINNED)))
    (tmp_path / ".litellm").mkdir(mode=0o700)
    announced: Final = Event()
    echo: Final = click.echo

    def echo_noting_the_wait(message: str | None = None, err: bool = False) -> None:
        echo(message, err=err)
        if message is not None and message.startswith("Waiting for a lite upgrade"):
            announced.set()

    monkeypatch.setattr(click, "echo", echo_noting_the_wait)
    holding: Final = Event()

    def running_upgrade() -> None:
        with FileLock(str(tmp_path / ".litellm" / "upgrade.lock")):
            holding.set()
            announced.wait(30)

    with ThreadPoolExecutor(1) as pool:
        upgrade: Final = pool.submit(running_upgrade)
        holding.wait(30)
        result: Final = CliRunner().invoke(
            cli,
            ["update"],
            env={"HOME": str(tmp_path), "PATH": str(tmp_path / "empty"), "PYTHONDONTWRITEBYTECODE": "1"},
        )
        upgrade.result()
    assert result.exit_code == 0, result.output
    assert "Waiting for a lite upgrade that is already running to finish" in result.output
    assert upgrades.read_text() == "ran\n"


def test_an_upgrade_still_running_when_the_wait_ends_is_reported_as_running_not_as_an_unusable_lock(tmp_path: Path):
    with FileLock(str(tmp_path / "upgrade.lock")):
        with pytest.raises(click.ClickException) as refusal:
            acquire_upgrade_lock(upgrade_lock(tmp_path, timeout=0.2), "Waiting for a lite upgrade")
    assert "still going" in refusal.value.message
    assert "sudo rm" not in refusal.value.message


LITE_UPDATE_WITH_A_STAND_IN_BYTECODE_STEP: Final = """
import importlib, pathlib, signal, sys
from litellm.proxy.client.cli import cli
update = importlib.import_module("litellm.proxy.client.cli.commands.update")
sys.prefix = sys.argv[1]
update.compile_command = lambda prefix, environ: tuple(sys.argv[3:])
try:
    cli(["update"])
finally:
    pathlib.Path(sys.argv[2]).write_text(str(signal.getsignal(signal.SIGHUP) is signal.SIG_DFL))
"""
STEP_THAT_FINISHES_ONCE_TOLD: Final = """
import pathlib, sys, time
pathlib.Path(sys.argv[1]).write_text("started")
for beat in range(1200):
    if pathlib.Path(sys.argv[2]).exists():
        break
    time.sleep(0.05)
pathlib.Path(sys.argv[1]).write_text("finished")
"""


def test_closing_the_terminal_during_lite_updates_bytecode_step_lets_the_step_finish_under_the_lock(tmp_path: Path):
    _uv_in_home_recording_upgrades(tmp_path)
    (tmp_path / ".litellm").mkdir(mode=0o700)
    progress: Final = tmp_path / "progress"
    told_to_finish: Final = tmp_path / "told_to_finish"
    hangup_handler_restored: Final = tmp_path / "hangup_handler_restored"
    lite: Final = subprocess.Popen(
        (
            sys.executable,
            "-I",
            "-c",
            LITE_UPDATE_WITH_A_STAND_IN_BYTECODE_STEP,
            str(_tool_env(tmp_path, UNPINNED)),
            str(hangup_handler_restored),
            *(sys.executable, "-c", STEP_THAT_FINISHES_ONCE_TOLD, str(progress), str(told_to_finish)),
        ),
        env={**os.environ, "HOME": str(tmp_path), "PATH": str(tmp_path / "empty")},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline: Final = time.monotonic() + 60
    while not progress.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    lite.send_signal(signal.SIGHUP)
    told_to_finish.touch()
    assert lite.wait(60) == 0
    assert progress.read_text() == "finished"
    assert hangup_handler_restored.read_text() == "True"
    with FileLock(str(tmp_path / ".litellm" / "upgrade.lock"), timeout=0):
        pass


@pytest.mark.parametrize(
    ("uid", "prefix_owner", "home_owner", "expected"),
    [
        (0, 501, 501, True),
        (0, 0, 501, True),
        (0, 501, 0, True),
        (0, 0, 0, False),
        (501, 501, 501, False),
        (None, 501, 501, False),
    ],
)
def test_only_root_running_another_users_install_or_home_folder_counts_as_sudo_lite(
    tmp_path: Path, uid: int | None, prefix_owner: int, home_owner: int, expected: bool
):
    prefix: Final = tmp_path / "tools" / "litellm"
    home: Final = tmp_path / "home"
    owners: Final = MappingProxyType({prefix: prefix_owner, home: home_owner})
    assert root_runs_another_users_lite(prefix, home / ".litellm", uid, owners.__getitem__) is expected


def test_root_never_counts_an_install_it_cannot_read_as_its_own(tmp_path: Path):
    assert root_runs_another_users_lite(tmp_path / "missing", tmp_path / ".litellm", 0) is True


def _uv_in_home_recording_upgrades(home: Path) -> Path:
    upgrades: Final = home / "upgrades"
    uv: Final = home / ".local" / "bin" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text(f"#!/bin/sh\necho ran >> {upgrades}\n", encoding="utf-8")
    uv.chmod(0o755)
    return upgrades


@contextmanager
def _unchangeable(folder: Path, mode: int) -> Iterator[None]:
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(mode)
    try:
        yield
    finally:
        folder.chmod(0o755)


@pytest.mark.skipif(RUNS_AS_ROOT, reason="root can change every folder")
def test_the_daily_upgrade_never_starts_while_a_folder_in_the_install_belongs_to_another_user(tmp_path: Path):
    with _unchangeable(tmp_path / "lib" / "yaml" / "__pycache__", 0o555):
        ran, state = _background(tmp_path)
    assert ran == []
    assert state.latest_version == "1.111.0"


@pytest.mark.skipif(RUNS_AS_ROOT, reason="root can change every folder")
def test_a_folder_outside_the_install_that_the_user_cannot_change_never_stops_the_daily_upgrade(tmp_path: Path):
    (tmp_path / "lib64").symlink_to("/")
    assert _background(tmp_path)[0] == [UPGRADE_TO_1_111_0]


@pytest.mark.skipif(RUNS_AS_ROOT, reason="root can change every folder")
@pytest.mark.parametrize(
    ("folder", "mode"),
    [(".", 0o555), ("lib/python3.12/site-packages/yaml/__pycache__", 0o000), ("lib", 0o600)],
    ids=["the install folder", "a root-only __pycache__", "a folder the user cannot enter"],
)
def test_lite_update_gives_the_chown_fix_and_never_upgrades_an_install_with_a_folder_the_user_cannot_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, mode: int
):
    upgrades: Final = _uv_in_home_recording_upgrades(tmp_path)
    prefix: Final = tmp_path / "tool"
    prefix.mkdir()
    monkeypatch.setattr("sys.prefix", str(_tool_env(prefix, UNPINNED)))
    with _unchangeable(prefix / folder, mode):
        result: Final = CliRunner().invoke(cli, ["update"], env={"HOME": str(tmp_path), "PATH": str(tmp_path / "empty")})
    assert result.exit_code == 1
    assert f'sudo chown -R "$(id -un)" {prefix}' in result.output
    assert not upgrades.exists()


@pytest.mark.skipif(RUNS_AS_ROOT, reason="needs a test folder that root does not own")
def test_sudo_lite_update_refuses_to_upgrade_another_users_install_and_leaves_no_root_owned_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    upgrades: Final = _uv_in_home_recording_upgrades(tmp_path)
    monkeypatch.setattr("sys.prefix", str(_tool_env(tmp_path, UNPINNED)))
    monkeypatch.setattr("os.geteuid", lambda: 0)
    result: Final = CliRunner().invoke(cli, ["update"], env={"HOME": str(tmp_path), "PATH": str(tmp_path / "empty")})
    assert result.exit_code == 1
    assert "without sudo" in result.output
    assert not upgrades.exists()
    assert not (tmp_path / ".litellm").exists()


def test_auto_update_config_defaults_on_and_can_be_turned_off():
    from litellm.proxy.client.cli.commands.config import auto_update_enabled

    assert auto_update_enabled() is True
    assert CliRunner().invoke(cli, ["config", "set", "auto_update", "off"]).exit_code == 0
    assert auto_update_enabled() is False


def test_background_update_upgrades_the_install_lite_runs_from_without_the_proxy_credentials(tmp_path: Path):
    tool_dir: Final = tmp_path / "tools"
    (tool_dir / "litellm").mkdir(parents=True)
    envs: Final[list[Mapping[str, str]]] = []

    def run(command: tuple[str, ...], env: Mapping[str, str], cwd: Path, timeout: float | None) -> int:
        envs.append(env)
        return 0

    background_update(
        state_path=tmp_path / "state" / "update_check.json",
        prefix=_tool_env(tool_dir / "litellm", _receipt_linking_lite_into(tmp_path / "bin")),
        auto_update=True,
        proxy_running=lambda: False,
        environ={
            "PATH": "/usr/bin",
            "UV_TOOL_DIR": str(tmp_path / "other-tools"),
            "UV_TOOL_BIN_DIR": str(tmp_path / "other-bin"),
            "LITELLM_PROXY_API_KEY": "key",
        },
        installed=lambda: "1.110.0",
        fetch_latest=lambda cutoff: "1.111.0",
        run=run,
        which=_which_uv,
    )
    assert envs[0] == {"PATH": "/usr/bin", "UV_TOOL_DIR": str(tool_dir), "UV_TOOL_BIN_DIR": str(tmp_path / "bin")}
    assert len(envs) == 2
    assert [env for env in envs if "LITELLM_PROXY_API_KEY" in env] == []
