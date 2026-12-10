import contextlib
import os
import signal
import socket
import subprocess
import sys
from typing import Optional
from unittest.mock import patch

import pytest

from litellm.proxy.client.cli.commands.autoroute import process as process_module
from litellm.proxy.client.cli.commands.autoroute.process import (
    PidRecord,
    ProcessLaunchError,
    UpError,
    clear_pid_record,
    is_port_available,
    is_running,
    launch_proxy,
    missing_proxy_runtime_modules,
    poll_liveliness,
    read_pid_record,
    terminate,
    write_pid_record,
)


class FakeProcess:
    def __init__(self, returncode: Optional[int] = None):
        self.returncode = returncode

    def poll(self) -> Optional[int]:
        return self.returncode


class FakeResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code


class TestIsPortAvailable:
    def test_true_for_a_free_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            free_port = sock.getsockname()[1]
        assert is_port_available(free_port) is True

    def test_false_while_another_socket_holds_the_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            held_port = sock.getsockname()[1]
            assert is_port_available(held_port) is False


class TestLaunchProxy:
    def test_binds_loopback_only_not_all_interfaces(self, tmp_path):
        """proxy_cli.py's own --host default is 0.0.0.0 -- without an explicit override here, the
        ephemeral proxy would be reachable from other hosts on the network despite base_url always
        being built from 127.0.0.1, exposing its unauthenticated-until-master-key-lands routes."""
        config_path = tmp_path / "config.yaml"
        log_path = tmp_path / "proxy.log"

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(config_path, 12345, log_path)

        args = mock_popen.call_args[0][0]
        assert "--host" in args
        assert args[args.index("--host") + 1] == "127.0.0.1"

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups only")
    def test_starts_proxy_in_dedicated_process_group(self, monkeypatch, tmp_path):
        config_path = tmp_path / "config.yaml"
        log_path = tmp_path / "proxy.log"
        real_popen = subprocess.Popen

        def _spawn_sleep(
            cmd: list[str],
            stdout: object = None,
            stderr: object = None,
            start_new_session: bool = False,
        ) -> subprocess.Popen[bytes]:
            return real_popen(
                [sys.executable, "-I", "-c", "import time; time.sleep(30)"],
                stdout=stdout,
                stderr=stderr,
                start_new_session=start_new_session,
            )

        monkeypatch.setattr(process_module.subprocess, "Popen", _spawn_sleep)

        proc = launch_proxy(config_path, 12345, log_path)
        try:
            assert os.getpgid(proc.pid) == proc.pid
            assert os.getpgid(proc.pid) != os.getpgrp()
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)


class TestPidRecordRoundTrip:
    def test_write_then_read_round_trips(self, tmp_path):
        path = tmp_path / "pid.json"
        record = PidRecord(pid=123, port=4000, config_path="/tmp/config.yaml", log_path="/tmp/proxy.log")

        write_pid_record(record, path)

        assert read_pid_record(path) == record

    def test_read_missing_file_returns_none(self, tmp_path):
        assert read_pid_record(tmp_path / "missing.json") is None

    def test_read_raises_clean_error_on_corrupt_content(self, tmp_path):
        path = tmp_path / "pid.json"
        path.write_text("not json at all {{{")

        with pytest.raises(UpError, match="invalid or unexpected JSON"):
            read_pid_record(path)

    def test_clear_removes_an_existing_record(self, tmp_path):
        path = tmp_path / "pid.json"
        write_pid_record(PidRecord(pid=1, port=1, config_path="a", log_path="b"), path)
        assert path.exists()

        clear_pid_record(path)

        assert not path.exists()

    def test_clear_missing_file_is_a_no_op(self, tmp_path):
        clear_pid_record(tmp_path / "missing.json")

    def test_write_creates_parent_directories(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "pid.json"

        write_pid_record(PidRecord(pid=1, port=1, config_path="a", log_path="b"), path)

        assert path.exists()


class TestIsRunning:
    def test_current_process_is_running(self):
        assert is_running(os.getpid()) is True

    def test_huge_unlikely_pid_is_not_running(self):
        assert is_running(2**30) is False

    def test_permission_error_from_kill_is_treated_as_running(self, monkeypatch):
        def fake_kill(pid: int, sig: int) -> None:
            raise PermissionError("not permitted to signal this pid")

        monkeypatch.setattr(process_module.os, "kill", fake_kill)

        assert is_running(999) is True


class TestPollLiveliness:
    def test_succeeds_when_health_check_returns_200_quickly(self, monkeypatch, tmp_path):
        monkeypatch.setattr(process_module.requests, "get", lambda url, timeout: FakeResponse(200))

        poll_liveliness("http://127.0.0.1:4000", tmp_path / "proxy.log", FakeProcess(), timeout=5.0)

    def test_raises_with_log_tail_when_timeout_elapses(self, monkeypatch, tmp_path):
        log_path = tmp_path / "proxy.log"
        log_path.write_text("line one\nline two\nline three\n")
        monkeypatch.setattr(process_module.requests, "get", lambda url, timeout: FakeResponse(500))
        monkeypatch.setattr(process_module.time, "sleep", lambda seconds: None)

        with pytest.raises(ProcessLaunchError) as exc_info:
            poll_liveliness("http://127.0.0.1:4000", log_path, FakeProcess(), timeout=0.05)

        assert "never became healthy" in str(exc_info.value)
        assert "line three" in str(exc_info.value)

    def test_raises_immediately_when_process_already_exited(self, tmp_path):
        log_path = tmp_path / "proxy.log"
        log_path.write_text("crash log line")

        with pytest.raises(ProcessLaunchError) as exc_info:
            poll_liveliness("http://127.0.0.1:4000", log_path, FakeProcess(returncode=1), timeout=5.0)

        assert "exited early" in str(exc_info.value)
        assert "crash log line" in str(exc_info.value)


class TestMissingProxyRuntimeModules:
    def test_flags_absent_modules_only(self, monkeypatch):
        """A thin litellm[cli] install lacks the proxy runtime; the missing ones must be reported
        (by name, for an actionable error) while modules that are importable are not."""
        monkeypatch.setattr(
            process_module,
            "_PROXY_RUNTIME_MODULES",
            ("os", "litellm_autoroute_definitely_absent_pkg", "socket"),
        )

        assert missing_proxy_runtime_modules() == ("litellm_autoroute_definitely_absent_pkg",)

    def test_empty_when_all_present(self, monkeypatch):
        monkeypatch.setattr(process_module, "_PROXY_RUNTIME_MODULES", ("os", "socket"))

        assert missing_proxy_runtime_modules() == ()


def _spawn_detached_master_and_worker(ignore_sigterm_in_worker: bool = False) -> tuple[int, int, int]:
    """Spawn a reparented session-leader master and child worker holding a listening port."""
    worker_setup = (
        "import signal, socket, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        if ignore_sigterm_in_worker
        else "import socket, time; "
    )
    master_script = (
        "import os, socket, subprocess, sys, time\n"
        "sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "sock.bind(('127.0.0.1', 0))\n"
        "sock.listen(1)\n"
        "port = sock.getsockname()[1]\n"
        "fd = sock.fileno()\n"
        f"worker_code = {worker_setup!r} + f's = socket.fromfd({{fd}}, socket.AF_INET, socket.SOCK_STREAM); time.sleep(30)'\n"
        "worker = subprocess.Popen([sys.executable, '-I', '-c', worker_code], pass_fds=(fd,))\n"
        "sock.close()\n"
        "print(f'{os.getpid()} {port} {worker.pid}', flush=True)\n"
        "time.sleep(30)\n"
    )
    launcher_script = (
        "import subprocess, sys\n"
        f"master = subprocess.Popen([sys.executable, '-I', '-c', {master_script!r}], "
        "stdout=subprocess.PIPE, text=True, start_new_session=True)\n"
        "assert master.stdout is not None\n"
        "print(master.stdout.readline(), end='', flush=True)\n"
    )
    launcher = subprocess.Popen([sys.executable, "-I", "-c", launcher_script], stdout=subprocess.PIPE, text=True)
    assert launcher.stdout is not None
    line = launcher.stdout.readline().strip()
    launcher.wait(timeout=5.0)
    master_pid_str, port_str, worker_pid_str = line.split()
    return int(master_pid_str), int(port_str), int(worker_pid_str)


class TestTerminate:
    def test_no_op_when_pid_is_not_running(self):
        unlikely_pid = 2**30
        assert is_running(unlikely_pid) is False
        terminate(unlikely_pid, grace_period=0.1)
        assert is_running(unlikely_pid) is False

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups only")
    def test_terminates_master_and_child_worker_holding_port(self):
        master_pid, port, worker_pid = _spawn_detached_master_and_worker()
        try:
            assert is_running(master_pid) is True
            assert is_running(worker_pid) is True
            assert is_port_available(port) is False

            terminate(master_pid, grace_period=2.0)

            assert is_running(master_pid) is False
            assert is_running(worker_pid) is False
            assert is_port_available(port) is True
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(master_pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                os.kill(worker_pid, signal.SIGKILL)

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups only")
    def test_escalates_to_sigkill_when_worker_ignores_sigterm_after_master_exits(self):
        master_pid, port, worker_pid = _spawn_detached_master_and_worker(ignore_sigterm_in_worker=True)
        try:
            assert is_running(master_pid) is True
            assert is_running(worker_pid) is True
            assert is_port_available(port) is False

            terminate(master_pid, grace_period=0.3)

            assert is_running(master_pid) is False
            assert is_running(worker_pid) is False
            assert is_port_available(port) is True
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(master_pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                os.kill(worker_pid, signal.SIGKILL)

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups only")
    def test_does_not_kill_callers_process_group_when_pid_shares_pgid(self):
        child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"])
        try:
            assert os.getpgid(child.pid) == os.getpgrp()

            terminate(child.pid, grace_period=1.0)
            child.wait(timeout=2.0)

            assert child.returncode is not None
            assert is_running(os.getpid()) is True
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2.0)
