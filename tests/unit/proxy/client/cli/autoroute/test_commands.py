import contextlib
import json
import os
import queue
import signal
import socket
import stat
import threading
from pathlib import Path
from typing import Optional

import click
import pytest
import yaml
from click.testing import CliRunner
from filelock import FileLock, Timeout

from litellm.proxy.client.cli.commands.claude_settings import ClaudeSettingsError
from litellm.proxy.client.cli.commands.autoroute import commands as commands_module
from litellm.proxy.client.cli.commands.autoroute import process as process_module
from litellm.proxy.client.cli.commands.autoroute.commands import autoroute_group, start, stop
from litellm.proxy.client.cli.commands.autoroute.process import PidRecord, ProcessLaunchError, write_pid_record
from litellm.proxy.client.cli.commands.up import BackupRecord as ClaudeBackupRecord
from litellm.proxy.client.cli.commands.up import write_backup
from litellm.proxy.client.cli.commands.update import upgrade_lock


class FakeProcess:
    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self.returncode


def _patch_paths(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    log_path = tmp_path / "proxy.log"
    claude_settings_path = tmp_path / "claude_settings.json"
    backup_path = tmp_path / "backup.json"
    pid_record_path = tmp_path / "pid.json"

    monkeypatch.setattr(commands_module, "CONFIG_PATH", config_path)
    monkeypatch.setattr(commands_module, "LOG_PATH", log_path)
    monkeypatch.setattr(commands_module, "CLAUDE_SETTINGS_PATH", claude_settings_path)
    monkeypatch.setattr(commands_module, "AUTOROUTE_BACKUP_PATH", backup_path)
    monkeypatch.setattr(process_module, "PID_RECORD_PATH", pid_record_path)

    return config_path, log_path, claude_settings_path, backup_path, pid_record_path


@pytest.fixture(autouse=True)
def _restore_signal_handlers():
    stop_signals = (*commands_module._STOP_SIGNALS, *commands_module._TERMINAL_STOP_SIGNALS)
    saved = [signal.getsignal(stop_signal) for stop_signal in stop_signals]
    yield
    for stop_signal, handler in zip(stop_signals, saved):
        signal.signal(stop_signal, handler)


def _upgrade_lock_held(home: Path) -> bool:
    try:
        with FileLock(str(home / ".litellm" / "upgrade.lock"), timeout=0):
            return False
    except Timeout:
        return True


def _announced_upgrade_waits(monkeypatch) -> "queue.SimpleQueue[str]":
    announcements: queue.SimpleQueue[str] = queue.SimpleQueue()
    echo = click.echo

    def echo_and_record(message=None, *args, **kwargs):
        echo(message, *args, **kwargs)
        if "Waiting for a lite upgrade" in str(message):
            announcements.put(str(message))

    monkeypatch.setattr(click, "echo", echo_and_record)
    return announcements


def _until_start_waits(announcements: "queue.SimpleQueue[str]") -> None:
    with contextlib.suppress(queue.Empty):
        announcements.get(timeout=30)


def _silence_signal_handling(monkeypatch):
    monkeypatch.setattr(commands_module.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(commands_module.atexit, "register", lambda *a, **k: None)
    monkeypatch.setattr(commands_module, "stream_log", lambda *a, **k: None)


class TestStartCommand:
    def setup_method(self):
        self.runner = CliRunner()

    def test_refuses_when_never_configured(self, monkeypatch, tmp_path):
        _patch_paths(monkeypatch, tmp_path)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "lite autoroute configure" in result.output

    def test_surfaces_clean_error_on_empty_config_file(self, monkeypatch, tmp_path):
        """A `configure` killed between secure_create's O_TRUNC and the write completing leaves an
        empty config.yaml on disk -- yaml.safe_load(empty) returns None, and validating None as the
        generated-config model raises a raw pydantic.ValidationError if uncaught."""
        config_path, _log_path, _settings_path, _backup_path, _pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text("")
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "lite autoroute configure" in result.output

    def test_refuses_with_actionable_error_when_proxy_runtime_missing(self, monkeypatch, tmp_path):
        """`start` launches a real litellm proxy, which the thin `litellm[cli]` install cannot run.
        It must fail fast with an actionable message pointing at the proxy install, before it ever
        tries to launch the doomed subprocess (which would otherwise die with a bare ImportError)."""
        config_path, _log_path, _settings_path, _backup_path, _pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        monkeypatch.setattr(commands_module, "missing_proxy_runtime_modules", lambda: ("fastapi", "websockets"))

        def _fail_if_launched(*args, **kwargs):
            raise AssertionError("launch_proxy must not run when the proxy runtime is missing")

        monkeypatch.setattr(commands_module, "launch_proxy", _fail_if_launched)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "fastapi, websockets" in result.output
        assert "litellm[proxy]" in result.output

    def test_refuses_when_pid_record_exists_and_process_still_running(self, monkeypatch, tmp_path):
        config_path, _log_path, _settings_path, _backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        write_pid_record(
            PidRecord(pid=123, port=4000, config_path=str(config_path), log_path="/tmp/proxy.log"), pid_record_path
        )
        monkeypatch.setattr(commands_module, "is_running", lambda pid, port: True)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "already running" in result.output
        assert "lite autoroute stop" in result.output
        assert config_path.read_text() == yaml.safe_dump({"model_list": []})

    def test_refuses_when_backup_exists_after_an_unclean_crash(self, monkeypatch, tmp_path):
        """A prior `start` that was SIGKILL'd leaves no live pid but does leave a stale backup file.

        Without this guard, a fresh `start` would overwrite that backup with the currently-patched
        (not original) Claude settings, so `stop`/Ctrl-C would restore the wrong content forever.
        """
        config_path, _log_path, claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"env": {"ANTHROPIC_AUTH_TOKEN": "stale-patched-token"}}))
        write_backup(ClaudeBackupRecord(existed=True, content={"theme": "dark"}), backup_path)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "already exists" in result.output
        assert "lite autoroute stop" in result.output
        assert json.loads(backup_path.read_text())["content"] == {"theme": "dark"}

    def test_happy_path_patches_settings_then_restores_everything_on_stop(self, monkeypatch, tmp_path):
        config_path, log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        original_settings = {"theme": "dark"}
        claude_settings_path.write_text(json.dumps(original_settings))
        _silence_signal_handling(monkeypatch)

        fake_process = FakeProcess(pid=99999)
        terminate_calls = []
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: fake_process)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fixed-master-key")

        captured = {}

        def fake_wait(self, timeout=None):
            captured["settings"] = json.loads(claude_settings_path.read_text())
            captured["backup_existed"] = backup_path.exists()
            captured["settings_mode"] = stat.S_IMODE(claude_settings_path.stat().st_mode)
            return True

        monkeypatch.setattr("threading.Event.wait", fake_wait)

        result = self.runner.invoke(start)

        assert result.exit_code == 0, result.output
        assert captured["backup_existed"] is True
        assert captured["settings"]["theme"] == "dark"
        assert captured["settings"]["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:5483"
        assert captured["settings"]["env"]["ANTHROPIC_AUTH_TOKEN"] == "fixed-master-key"
        assert captured["settings"]["env"]["ENABLE_TOOL_SEARCH"] == "true"
        assert "apiKeyHelper" not in captured["settings"]
        # The ephemeral proxy serves only the autorouter, so a starting model left by
        # `lite configure claude --model` or a user pin would 400 on the first message.
        assert captured["settings"]["model"] == "autorouter"
        assert captured["settings"]["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "autorouter"
        assert captured["settings"]["statusLine"]["command"].endswith("statusline.py")
        assert captured["settings_mode"] == 0o600

        assert terminate_calls == [99999]
        assert not pid_record_path.exists()
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == original_settings

        written_config = yaml.safe_load(config_path.read_text())
        assert written_config["general_settings"]["master_key"] == "fixed-master-key"
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600

    def test_no_upgrade_can_start_until_the_proxy_is_recorded_and_booted(self, monkeypatch, tmp_path):
        config_path, _log_path, _claude_settings_path, _backup_path, pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        monkeypatch.setenv("HOME", str(tmp_path))
        _silence_signal_handling(monkeypatch)
        held = {}

        def launch(*args, **kwargs):
            held["launch"] = _upgrade_lock_held(tmp_path)
            return FakeProcess(pid=99999)

        def booted(*args, **kwargs):
            held["boot"] = _upgrade_lock_held(tmp_path) and pid_record_path.exists()

        def serve(self, timeout=None):
            held["serving"] = _upgrade_lock_held(tmp_path)
            return True

        monkeypatch.setattr(commands_module, "launch_proxy", launch)
        monkeypatch.setattr(commands_module, "poll_liveliness", booted)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr("threading.Event.wait", serve)

        result = self.runner.invoke(start)

        assert result.exit_code == 0, result.output
        assert held == {"launch": True, "boot": True, "serving": False}

    @pytest.mark.parametrize("root_for_another_user", [False, True])
    def test_waits_for_a_running_upgrade_to_finish_before_booting_the_proxy(
        self, monkeypatch, tmp_path, root_for_another_user
    ):
        config_path, *_ = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(commands_module, "root_runs_this_lite_for_another_user", lambda: root_for_another_user)
        _silence_signal_handling(monkeypatch)
        upgrading = threading.Event()
        announcements = _announced_upgrade_waits(monkeypatch)
        upgrade_finished = []

        def upgrade():
            with upgrade_lock(tmp_path / ".litellm"):
                upgrading.set()
                _until_start_waits(announcements)
                upgrade_finished.append(True)

        upgrader = threading.Thread(target=upgrade)
        upgrader.start()
        upgrading.wait()
        launched_after_upgrade = []

        def launch(*args, **kwargs):
            launched_after_upgrade.append(upgrade_finished == [True])
            return FakeProcess(pid=99999)

        monkeypatch.setattr(commands_module, "launch_proxy", launch)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr("threading.Event.wait", lambda self, timeout=None: True)

        result = self.runner.invoke(start)
        upgrader.join()

        assert result.exit_code == 0, result.output
        assert "Waiting for a lite upgrade to finish" in result.output
        assert launched_after_upgrade == [True]

    def test_a_start_by_root_for_another_user_leaves_no_root_owned_upgrade_lock_in_their_home(
        self, monkeypatch, tmp_path
    ):
        config_path, *_ = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(commands_module, "root_runs_this_lite_for_another_user", lambda: True)
        _silence_signal_handling(monkeypatch)
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=99999))
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr("threading.Event.wait", lambda self, timeout=None: True)

        result = self.runner.invoke(start)

        assert result.exit_code == 0, result.output
        assert not (tmp_path / ".litellm" / "upgrade.lock").exists()

    def test_a_start_that_waited_on_an_upgrade_refuses_when_another_start_took_over_claude_code_meanwhile(
        self, monkeypatch, tmp_path
    ):
        config_path, _log_path, claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:4100"}}))
        monkeypatch.setenv("HOME", str(tmp_path))
        _silence_signal_handling(monkeypatch)
        upgrading = threading.Event()
        announcements = _announced_upgrade_waits(monkeypatch)

        def upgrade_then_another_start_boots():
            with upgrade_lock(tmp_path / ".litellm"):
                upgrading.set()
                _until_start_waits(announcements)
                write_backup(ClaudeBackupRecord(existed=True, content={"theme": "dark"}), backup_path)

        other = threading.Thread(target=upgrade_then_another_start_boots)
        other.start()
        upgrading.wait()
        launched = []

        def launch(*args, **kwargs):
            launched.append(True)
            return FakeProcess(pid=99999)

        monkeypatch.setattr(commands_module, "launch_proxy", launch)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr("threading.Event.wait", lambda self, timeout=None: True)

        result = self.runner.invoke(start)
        other.join()

        assert result.exit_code != 0
        assert "lite autoroute stop" in result.output
        assert launched == []
        assert json.loads(backup_path.read_text())["content"] == {"theme": "dark"}
        assert _upgrade_lock_held(tmp_path) is False

    def test_start_explains_an_upgrade_lock_it_cannot_open_and_leaves_claude_code_alone(self, monkeypatch, tmp_path):
        config_path, _log_path, claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        lock_path = tmp_path / ".litellm" / "upgrade.lock"
        lock_path.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(tmp_path))
        _silence_signal_handling(monkeypatch)
        launched = []
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: launched.append(True))
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)

        result = self.runner.invoke(start)

        assert result.exit_code == 1
        assert str(lock_path) in result.output
        assert launched == []
        assert json.loads(claude_settings_path.read_text()) == {"theme": "dark"}
        assert not backup_path.exists()

    def test_start_explains_an_upgrade_lock_that_becomes_unusable_while_it_waits(self, monkeypatch, tmp_path):
        config_path, _log_path, claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        lock_path = tmp_path / ".litellm" / "upgrade.lock"
        monkeypatch.setenv("HOME", str(tmp_path))
        _silence_signal_handling(monkeypatch)
        upgrading = threading.Event()
        announcements = _announced_upgrade_waits(monkeypatch)
        unusable_lock = tmp_path / ".litellm" / "unusable.lock"

        def upgrade_that_leaves_an_unusable_lock():
            with upgrade_lock(tmp_path / ".litellm"):
                unusable_lock.symlink_to(tmp_path)
                upgrading.set()
                _until_start_waits(announcements)
                os.replace(unusable_lock, lock_path)

        upgrader = threading.Thread(target=upgrade_that_leaves_an_unusable_lock)
        upgrader.start()
        upgrading.wait()
        launched = []
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: launched.append(True))
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)

        result = self.runner.invoke(start)
        upgrader.join()

        assert result.exit_code == 1
        assert "Waiting for a lite upgrade to finish" in result.output
        assert str(lock_path) in result.output
        assert launched == []
        assert json.loads(claude_settings_path.read_text()) == {"theme": "dark"}
        assert not backup_path.exists()

    def test_teardown_reports_clean_error_when_backup_is_corrupt(self, monkeypatch, tmp_path):
        """A corrupt backup at teardown time (e.g. a concurrent process wrote garbage to it) must
        not crash the whole command -- _restore_once in up.py handles the identical case in
        lite up the same way, echoing the error instead of propagating it."""
        config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        _silence_signal_handling(monkeypatch)

        fake_process = FakeProcess(pid=11111)
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: fake_process)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fixed-master-key")

        def fake_wait(self, timeout=None):
            backup_path.write_text("not json at all {{{")
            return True

        monkeypatch.setattr("threading.Event.wait", fake_wait)

        result = self.runner.invoke(start)

        assert result.exit_code == 0, result.output
        assert "invalid or unexpected JSON" in result.output
        assert not pid_record_path.exists()

    def test_surfaces_clean_error_and_cleans_up_when_health_check_fails(self, monkeypatch, tmp_path):
        config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        original_settings = {"theme": "dark"}
        claude_settings_path.write_text(json.dumps(original_settings))

        fake_process = FakeProcess(pid=555)
        terminate_calls = []

        def _raise_launch_error(*args, **kwargs):
            raise ProcessLaunchError("boom: proxy never became healthy")

        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: fake_process)
        monkeypatch.setattr(commands_module, "poll_liveliness", _raise_launch_error)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fixed-master-key")

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "boom" in result.output
        assert terminate_calls == [555]
        assert not pid_record_path.exists()
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == original_settings

    @pytest.mark.parametrize("interrupted_step", ["poll_liveliness", "write_claude_settings"])
    @pytest.mark.parametrize(
        "stop_signal", [getattr(signal, name) for name in ("SIGHUP", "SIGQUIT", "SIGINT") if hasattr(signal, name)]
    )
    def test_interrupting_startup_stops_the_proxy_and_leaves_claude_settings_as_they_were(
        self, monkeypatch, tmp_path, interrupted_step, stop_signal
    ):
        config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        original_settings = {"theme": "dark"}
        claude_settings_path.write_text(json.dumps(original_settings))
        terminate_calls = []
        step_itself = getattr(commands_module, interrupted_step)

        def _hang_up_after_the_step(*args, **kwargs):
            if interrupted_step != "poll_liveliness":
                step_itself(*args, **kwargs)
            signal.raise_signal(stop_signal)

        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=555))
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, interrupted_step, _hang_up_after_the_step)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))
        monkeypatch.setattr(commands_module, "stream_log", lambda *a, **k: None)
        monkeypatch.setattr(commands_module.atexit, "register", lambda *a, **k: None)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert terminate_calls == [555]
        assert not pid_record_path.exists()
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == original_settings

    @pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="SIGHUP is POSIX only")
    def test_start_keeps_an_inherited_ignored_hangup_and_still_stops_on_an_inherited_ignored_interrupt(
        self, monkeypatch, tmp_path
    ):
        config_path, _log_path, _settings_path, _backup_path, _pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        survived_the_hangup = []

        def _hang_up_then_interrupt(*args, **kwargs):
            signal.raise_signal(signal.SIGHUP)
            survived_the_hangup.append(True)
            signal.raise_signal(signal.SIGINT)

        terminate_calls = []
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=555))
        monkeypatch.setattr(commands_module, "poll_liveliness", _hang_up_then_interrupt)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))
        monkeypatch.setattr(commands_module, "install_statusline_script", lambda: pytest.fail("startup went on"))

        self.runner.invoke(start)

        assert survived_the_hangup == [True]
        assert terminate_calls == [555]
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN

    def test_interrupted_startup_reports_a_backup_it_cannot_restore(self, monkeypatch, tmp_path):
        config_path, _log_path, _settings_path, backup_path, _pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        write_settings = commands_module.write_claude_settings

        def _corrupt_the_backup_then_hang_up(*args, **kwargs):
            write_settings(*args, **kwargs)
            backup_path.write_text("{not json")
            signal.raise_signal(signal.SIGHUP if hasattr(signal, "SIGHUP") else signal.SIGINT)

        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=555))
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "write_claude_settings", _corrupt_the_backup_then_hang_up)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "invalid or unexpected JSON" in result.output

    def test_terminates_ephemeral_proxy_when_claude_settings_is_corrupt(self, monkeypatch, tmp_path):
        """The health check can pass and the proxy can come up fine, but if
        ~/.claude/settings.json turns out to be corrupt, the just-started proxy must not be left
        running with no pid record -- exactly the leak `lite autoroute stop` exists to clean up."""
        config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text("not json at all {{{")

        fake_process = FakeProcess(pid=777)
        terminate_calls = []
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: fake_process)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fixed-master-key")

        result = self.runner.invoke(start)

        assert result.exit_code != 0
        assert "invalid JSON" in result.output
        assert terminate_calls == [777]
        assert not pid_record_path.exists()
        assert not backup_path.exists()

    def test_a_status_line_install_failure_leaves_no_backup_behind(self, monkeypatch, tmp_path):
        # The install runs before the backup is written, so a failure cannot strand a backup that
        # would make every later `lite configure` / `lite autoroute start` think a session still owns settings.json
        config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))

        def boom():
            raise ClaudeSettingsError("disk full")

        fake_process = FakeProcess(pid=778)
        terminate_calls = []
        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: fake_process)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))
        monkeypatch.setattr(commands_module, "install_statusline_script", boom)
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fixed-master-key")

        result = self.runner.invoke(start)

        assert result.exit_code != 0 and "disk full" in result.output
        assert terminate_calls == [778]
        assert not pid_record_path.exists()
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == {"theme": "dark"}

    def test_start_uses_the_same_port_and_master_key_across_runs(self, monkeypatch, tmp_path):
        """The LIT-4607/LIT-4608 regression: a client configured against one session must keep
        working in the next, so consecutive runs must patch settings with an identical base URL
        and auth token, and the key must be minted exactly once."""
        config_path, _log_path, claude_settings_path, _backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        _silence_signal_handling(monkeypatch)

        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=42424))
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)

        mint_calls = []

        def _mint(n):
            mint_calls.append(n)
            return f"minted-key-{len(mint_calls)}"

        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", _mint)

        run_index = {"current": 0}
        captured = {}

        def fake_wait(self, timeout=None):
            captured[run_index["current"]] = json.loads(claude_settings_path.read_text())["env"]
            return True

        monkeypatch.setattr("threading.Event.wait", fake_wait)

        first = self.runner.invoke(start)
        run_index["current"] = 1
        second = self.runner.invoke(start)

        assert first.exit_code == 0, first.output
        assert second.exit_code == 0, second.output
        assert sorted(captured) == [0, 1]
        assert captured[0]["ANTHROPIC_BASE_URL"] == captured[1]["ANTHROPIC_BASE_URL"]
        assert captured[0]["ANTHROPIC_AUTH_TOKEN"] == captured[1]["ANTHROPIC_AUTH_TOKEN"]
        assert mint_calls == [32]

    def test_start_reuses_a_master_key_already_persisted_in_the_config(self, monkeypatch, tmp_path):
        config_path, _log_path, claude_settings_path, _backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        original_config = yaml.safe_dump({"model_list": [], "general_settings": {"master_key": "persisted-key"}})
        config_path.write_text(original_config)
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        _silence_signal_handling(monkeypatch)

        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=31313))
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)

        def _fail_mint(n):
            raise AssertionError("a persisted master key must be reused, never re-minted")

        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", _fail_mint)

        captured = {}

        def fake_wait(self, timeout=None):
            captured["env"] = json.loads(claude_settings_path.read_text())["env"]
            captured["config_text"] = config_path.read_text()
            return True

        monkeypatch.setattr("threading.Event.wait", fake_wait)

        result = self.runner.invoke(start)

        assert result.exit_code == 0, result.output
        assert captured["env"]["ANTHROPIC_AUTH_TOKEN"] == "persisted-key"
        assert captured["config_text"] == original_config

    def test_start_mints_a_fresh_key_when_the_persisted_master_key_is_blank(self, monkeypatch, tmp_path):
        config_path, _log_path, claude_settings_path, _backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": [], "general_settings": {"master_key": "   "}}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        _silence_signal_handling(monkeypatch)

        monkeypatch.setattr(commands_module, "launch_proxy", lambda *a, **k: FakeProcess(pid=21212))
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fresh-minted-key")

        captured = {}

        def fake_wait(self, timeout=None):
            captured["env"] = json.loads(claude_settings_path.read_text())["env"]
            return True

        monkeypatch.setattr("threading.Event.wait", fake_wait)

        result = self.runner.invoke(start)

        assert result.exit_code == 0, result.output
        assert captured["env"]["ANTHROPIC_AUTH_TOKEN"] == "fresh-minted-key"
        written_config = yaml.safe_load(config_path.read_text())
        assert written_config["general_settings"]["master_key"] == "fresh-minted-key"

    @pytest.mark.parametrize(
        ("command", "leading_args"),
        [(start, []), (autoroute_group, ["start"]), (autoroute_group, ["up"])],
        ids=["start", "group start", "deprecated up alias"],
    )
    def test_port_override_reaches_settings_launch_and_pid_record(self, monkeypatch, tmp_path, command, leading_args):
        """A --port override must flow to every consumer of the port, through the deprecated `up`
        alias too; a hardcoded default in any one of them would leave the patched settings pointing
        somewhere the proxy is not."""
        config_path, _log_path, claude_settings_path, _backup_path, pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        config_path.write_text(yaml.safe_dump({"model_list": []}))
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))
        _silence_signal_handling(monkeypatch)

        launched_ports = []

        def _fake_launch(config, port, log):
            launched_ports.append(port)
            return FakeProcess(pid=61616)

        monkeypatch.setattr(commands_module, "launch_proxy", _fake_launch)
        monkeypatch.setattr(commands_module, "poll_liveliness", lambda *a, **k: None)
        monkeypatch.setattr(commands_module, "is_port_available", lambda port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: None)
        monkeypatch.setattr(commands_module.secrets, "token_urlsafe", lambda n: "fixed-master-key")

        captured = {}

        def fake_wait(self, timeout=None):
            captured["env"] = json.loads(claude_settings_path.read_text())["env"]
            captured["pid_record"] = json.loads(pid_record_path.read_text())
            return True

        monkeypatch.setattr("threading.Event.wait", fake_wait)

        result = self.runner.invoke(command, [*leading_args, "--port", "6111"])

        assert result.exit_code == 0, result.output
        assert captured["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:6111"
        assert launched_ports == [6111]
        assert captured["pid_record"]["port"] == 6111

    def test_start_rejects_port_4000_which_the_child_proxy_rebinds_unpredictably(self, monkeypatch, tmp_path):
        """proxy_cli special-cases a busy port 4000 by silently rebinding to a random port,
        which would desync base_url from the child; start must refuse 4000 outright."""
        config_path, _log_path, _settings_path, backup_path, _pid_record_path = _patch_paths(monkeypatch, tmp_path)
        config_path.write_text(yaml.safe_dump({"model_list": []}))

        def _fail_launch(*args, **kwargs):
            raise AssertionError("launch_proxy must not run for port 4000")

        monkeypatch.setattr(commands_module, "launch_proxy", _fail_launch)

        result = self.runner.invoke(start, ["--port", "4000"])

        assert result.exit_code != 0
        assert "4000" in result.output
        assert not backup_path.exists()

    def test_start_refuses_when_the_port_is_busy_without_touching_any_state(self, monkeypatch, tmp_path):
        """A busy port must fail loudly before anything is minted, launched, or patched --
        never silently move to another port (the pre-fix behavior this ticket removes)."""
        config_path, _log_path, claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        original_config = yaml.safe_dump({"model_list": []})
        config_path.write_text(original_config)
        claude_settings_path.write_text(json.dumps({"theme": "dark"}))

        def _fail_launch(*args, **kwargs):
            raise AssertionError("launch_proxy must not run when the port is busy")

        monkeypatch.setattr(commands_module, "launch_proxy", _fail_launch)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            busy_port = sock.getsockname()[1]
            result = self.runner.invoke(start, ["--port", str(busy_port)])

        assert result.exit_code != 0
        assert str(busy_port) in result.output
        assert "lite autoroute stop" in result.output
        assert "--port" in result.output
        assert config_path.read_text() == original_config
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == {"theme": "dark"}


class TestStopCommand:
    def setup_method(self):
        self.runner = CliRunner()

    def test_restores_settings_and_terminates_when_process_still_running(self, monkeypatch, tmp_path):
        _config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        original_settings = {"theme": "dark"}
        write_backup(ClaudeBackupRecord(existed=True, content=original_settings), backup_path)
        claude_settings_path.write_text(json.dumps({"env": {"ANTHROPIC_AUTH_TOKEN": "fixed-master-key"}}))
        write_pid_record(PidRecord(pid=777, port=1234, config_path="c", log_path="l"), pid_record_path)

        terminate_calls = []
        monkeypatch.setattr(commands_module, "is_running", lambda pid, port: True)
        monkeypatch.setattr(commands_module, "terminate", lambda pid, port, **k: terminate_calls.append(pid))

        result = self.runner.invoke(stop)

        assert result.exit_code == 0, result.output
        assert "Stopped leftover ephemeral proxy" in result.output
        assert "Restored" in result.output
        assert terminate_calls == [777]
        assert not pid_record_path.exists()
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == original_settings

    def test_removes_settings_that_did_not_exist_before_start(self, monkeypatch, tmp_path):
        _config_path, _log_path, claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        write_backup(ClaudeBackupRecord(existed=False, content=None), backup_path)
        claude_settings_path.write_text(json.dumps({"env": {"ANTHROPIC_AUTH_TOKEN": "fixed-master-key"}}))

        result = self.runner.invoke(stop)

        assert result.exit_code == 0, result.output
        assert f"Removed {claude_settings_path} (it did not exist before `lite autoroute start`)." in result.output
        assert not claude_settings_path.exists()
        assert not backup_path.exists()

    def test_is_a_clean_no_op_when_nothing_is_running_and_no_backup_exists(self, monkeypatch, tmp_path):
        _config_path, _log_path, claude_settings_path, _backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )

        result = self.runner.invoke(stop)

        assert result.exit_code == 0, result.output
        assert "Nothing to restore." in result.output
        assert not claude_settings_path.exists()

    def test_clears_a_corrupt_pid_record_and_still_restores_settings(self, monkeypatch, tmp_path):
        """stop is specifically the crash-recovery path -- a pid file truncated by a mid-write
        crash must not block it from clearing the record and restoring Claude settings anyway."""
        _config_path, _log_path, claude_settings_path, backup_path, pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        pid_record_path.parent.mkdir(parents=True, exist_ok=True)
        pid_record_path.write_text("not json at all {{{")
        original_settings = {"theme": "dark"}
        write_backup(ClaudeBackupRecord(existed=True, content=original_settings), backup_path)
        claude_settings_path.write_text(json.dumps({"env": {"ANTHROPIC_AUTH_TOKEN": "fixed-master-key"}}))

        result = self.runner.invoke(stop)

        assert result.exit_code == 0, result.output
        assert "invalid or unexpected JSON" in result.output
        assert "Restored" in result.output
        assert not pid_record_path.exists()
        assert not backup_path.exists()
        assert json.loads(claude_settings_path.read_text()) == original_settings

    def test_surfaces_clean_error_when_backup_is_corrupt(self, monkeypatch, tmp_path):
        _config_path, _log_path, _claude_settings_path, backup_path, _pid_record_path = _patch_paths(
            monkeypatch, tmp_path
        )
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text("not json at all {{{")

        result = self.runner.invoke(stop)

        assert result.exit_code != 0
        assert "invalid or unexpected JSON" in result.output


class TestSubcommandNames:
    def test_start_and_stop_are_the_listed_commands(self):
        """`lite up` already routes an existing proxy into Claude Code, so the ephemeral proxy's
        launcher and its recovery path are listed as `start` and `stop`; the old names stay callable
        but are hidden from the listing."""
        runner = CliRunner()

        listing = runner.invoke(autoroute_group, ["--help"])
        assert listing.exit_code == 0, listing.output
        listed = {line.split()[0] for line in listing.output.splitlines() if line.startswith("  ")}
        assert {"configure", "start", "stop"} <= listed
        assert listed.isdisjoint({"up", "down"})

        for name in ("start", "stop", "up", "down"):
            result = runner.invoke(autoroute_group, [name, "--help"])
            assert result.exit_code == 0, result.output
            assert "Show this message and exit" in result.output

    def test_up_warns_then_behaves_like_start(self, monkeypatch, tmp_path):
        _patch_paths(monkeypatch, tmp_path)
        runner = CliRunner()

        result = runner.invoke(autoroute_group, ["up", "--port", "5555"])

        assert result.exit_code == 1, result.output
        assert "`lite autoroute up` is deprecated" in result.stderr
        assert "run `lite autoroute start` instead" in result.stderr
        assert "No config found. Run `lite autoroute configure` first." in result.output

    def test_down_warns_then_behaves_like_stop(self, monkeypatch, tmp_path):
        _patch_paths(monkeypatch, tmp_path)
        runner = CliRunner()

        result = runner.invoke(autoroute_group, ["down"])

        assert result.exit_code == 0, result.output
        assert "`lite autoroute down` is deprecated" in result.stderr
        assert "run `lite autoroute stop` instead" in result.stderr
        assert "Nothing to restore." in result.output
