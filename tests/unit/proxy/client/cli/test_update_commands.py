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
from pathlib import Path
from threading import Barrier, Event
from types import MappingProxyType
from typing import Final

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
    latest_stable_version,
    notify_and_schedule_update,
    read_state,
    root_runs_another_users_lite,
    run_quietly,
    schedule_update_check,
    update_state_path,
    upgrade_command,
    upgrade_lock,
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
):
    spawned: Final[list[bool]] = []
    notices: Final[list[str]] = []
    notify_and_schedule_update(
        subcommand,
        interactive=interactive,
        environ={"CI": "true"} if ci else {},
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
        installed="1.110.0",
        fetch_latest=lambda: latest,
        run=run,
        which=_which_uv,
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
    assert ran == [UPGRADE]
    assert state.latest_version == "1.111.0"


def _installed_module(prefix: Path) -> Path:
    module: Final = Path(sysconfig.get_path("purelib", vars={"base": str(prefix)})) / "litellm" / "proxy_server.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    return module


def _bytecode_after_upgrade(tmp_path: Path, environ: Mapping[str, str]) -> bool:
    module: Final = _installed_module(tmp_path)
    ran, _state = _background(tmp_path, environ=environ)
    assert ran[0] == UPGRADE
    for command in ran[1:]:
        subprocess.run(command, check=True)
    return Path(importlib.util.cache_from_source(str(module))).exists()


def test_the_upgrade_writes_the_bytecode_of_the_upgraded_files_before_any_proxy_boots_from_them(tmp_path: Path):
    assert _bytecode_after_upgrade(tmp_path, environ={}) is True


def test_the_upgrade_writes_no_bytecode_for_a_user_who_turned_bytecode_off(tmp_path: Path):
    assert _bytecode_after_upgrade(tmp_path, environ={"PYTHONDONTWRITEBYTECODE": "1"}) is False


def test_a_failed_upgrade_writes_no_bytecode(tmp_path: Path):
    assert _background(tmp_path, environ={}, returncode=1)[0] == [UPGRADE]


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
        installed="1.110.0",
        fetch_latest=lambda: "1.111.0",
        which=lambda name: str(slow_uv) if name == "uv" else None,
        compile_timeout=0.5,
    )
    assert finished.exists()


@pytest.mark.parametrize("latest", ["1.110.0", "1.109.5", "not-a-version"])
def test_background_update_leaves_the_install_alone_without_a_newer_release(tmp_path: Path, latest: str):
    assert _background(tmp_path, latest=latest)[0] == []


def test_background_update_lets_uv_decide_when_pypi_cannot_be_reached(tmp_path: Path):
    ran, state = _background(tmp_path, latest=None)
    assert ran == [UPGRADE]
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
        installed="1.110.0",
        fetch_latest=lambda: "1.111.0",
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
    assert ran == [UPGRADE]


def test_auto_update_turned_off_still_records_the_latest_release_but_does_not_upgrade(tmp_path: Path):
    ran, state = _background(tmp_path, auto_update=False)
    assert ran == []
    assert state.latest_version == "1.111.0"


def test_first_interactive_launch_starts_one_check_and_the_next_waits_a_day(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    assert _launch(state_path) == (1, [])
    assert _launch(state_path) == (0, [])
    write_state(state_path, UpdateState(checked_at=NOW - CHECK_INTERVAL_SECONDS))
    assert _launch(state_path) == (1, [])


def test_lite_autoroute_shows_the_notice_but_leaves_the_daily_check_to_a_launch_that_boots_no_proxy(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    spawned, notices = _launch(state_path, subcommand="autoroute")
    assert (spawned, len(notices)) == (0, 1)
    assert _launch(state_path)[0] == 1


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


@pytest.mark.parametrize(
    ("project", "expected"),
    [
        ({"info": {"version": "1.111.1", "yanked": False}}, "1.111.1"),
        ({"info": {"version": "1.111.1", "yanked": True}}, None),
        ({"message": "Not Found"}, None),
    ],
)
def test_latest_stable_version_skips_yanked_and_malformed_projects(project: dict[str, object], expected: str | None):
    assert latest_stable_version(project) == expected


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
    assert _background(tmp_path)[0] == [UPGRADE]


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
        installed="1.110.0",
        fetch_latest=lambda: "1.111.0",
        run=run,
        which=_which_uv,
    )
    assert envs[0] == {"PATH": "/usr/bin", "UV_TOOL_DIR": str(tool_dir), "UV_TOOL_BIN_DIR": str(tmp_path / "bin")}
    assert len(envs) == 2
    assert [env for env in envs if "LITELLM_PROXY_API_KEY" in env] == []
