import os
import signal
import socket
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

    def test_relative_tls_paths_the_caller_exported_still_open_the_callers_files(self, tmp_path, monkeypatch):
        start_folder = tmp_path / "project"
        (start_folder / "certs").mkdir(parents=True)
        (start_folder / "corp-ca.pem").write_text("caller's bundle")
        monkeypatch.chdir(start_folder)
        monkeypatch.setenv("SSL_CERT_FILE", "corp-ca.pem")
        monkeypatch.setenv("REQUESTS_CA_BUNDLE", "./corp-ca.pem")
        monkeypatch.setenv("SSL_CERT_DIR", "certs")

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "lite" / "config.yaml", 12345, tmp_path / "lite" / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        assert (proxy_folder / proxy_environment["SSL_CERT_FILE"]).read_text() == "caller's bundle"
        assert (proxy_folder / proxy_environment["REQUESTS_CA_BUNDLE"]).read_text() == "caller's bundle"
        assert (proxy_folder / proxy_environment["SSL_CERT_DIR"]).samefile(start_folder / "certs")

    def test_tls_settings_that_name_no_file_in_the_callers_folder_pass_through_unchanged(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("SSL_VERIFY", "False")
        monkeypatch.setenv("SSL_CERT_FILE", "")
        monkeypatch.setenv("SSL_CERTIFICATE", "/etc/ssl/client.pem")

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "config.yaml", 12345, tmp_path / "proxy.log")

        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        assert proxy_environment["SSL_VERIFY"] == "False"
        assert proxy_environment["SSL_CERT_FILE"] == ""
        assert proxy_environment["SSL_CERTIFICATE"] == "/etc/ssl/client.pem"


def _raise_process_lookup(_pid: int) -> int:
    raise ProcessLookupError


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("session_of", "port_is_free", "group_exists", "expected_target"),
    [
        (lambda pid: pid, False, True, "group"),
        (_raise_process_lookup, False, True, "group"),
        (lambda pid: pid, False, False, "pid"),
        (lambda pid: pid - 1, False, True, "pid"),
        (_raise_process_lookup, True, True, "pid"),
    ],
    ids=[
        "launched_proxy_and_its_workers",
        "workers_left_by_a_dead_proxy_still_holding_its_port",
        "pid_leading_no_group",
        "group_leader_inside_another_session",
        "group_left_by_a_dead_leader_that_does_not_hold_the_port",
    ],
)
def test_terminate_signals_the_group_only_for_a_proxy_leading_its_own_session(
    monkeypatch, session_of, port_is_free, group_exists, expected_target
):
    proxy_pid = 4242
    sent: list[tuple[str, int, int]] = []

    def _killpg(pgid: int, sig: int) -> None:
        if not group_exists:
            raise ProcessLookupError
        sent.append(("group", pgid, sig))

    monkeypatch.setattr(process_module.os, "getsid", session_of)
    monkeypatch.setattr(process_module, "is_port_available", lambda port: port_is_free)
    monkeypatch.setattr(process_module.os, "killpg", _killpg)
    monkeypatch.setattr(process_module.os, "kill", lambda pid, sig: sent.append(("pid", pid, sig)))

    terminate(proxy_pid, 4321, grace_period=0)

    assert [signalled for signalled in sent if signalled[2] != 0] == [
        (expected_target, proxy_pid, signal.SIGTERM),
        (expected_target, proxy_pid, signal.SIGKILL),
    ]


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_terminate_leaves_the_rest_of_another_sessions_job_alone_after_its_leader_dies(monkeypatch):
    job_leader_pid = 4242
    sent: list[tuple[str, int]] = []

    def _session_of(pid: int) -> int:
        if ("pid", signal.SIGTERM) in sent:
            raise ProcessLookupError
        return pid - 1

    def _kill(_pid: int, sig: int) -> None:
        if ("pid", signal.SIGTERM) in sent:
            raise ProcessLookupError
        sent.append(("pid", sig))

    monkeypatch.setattr(process_module.os, "getsid", _session_of)
    monkeypatch.setattr(process_module.os, "killpg", lambda _pgid, sig: sent.append(("group", sig)))
    monkeypatch.setattr(process_module.os, "kill", _kill)

    terminate(job_leader_pid, 4321, grace_period=5)

    assert [signalled for signalled in sent if signalled[1] != 0] == [("pid", signal.SIGTERM)]


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_terminate_does_not_escalate_once_the_proxy_has_stopped(monkeypatch):
    sent: list[int] = []

    def _killpg(_pgid: int, sig: int) -> None:
        if signal.SIGTERM in sent:
            raise ProcessLookupError
        sent.append(sig)

    def _kill(_pid: int, sig: int) -> None:
        sent.append(sig)
        raise ProcessLookupError

    monkeypatch.setattr(process_module.os, "getsid", lambda pid: pid)
    monkeypatch.setattr(process_module.os, "killpg", _killpg)
    monkeypatch.setattr(process_module.os, "kill", _kill)

    terminate(4242, 4321, grace_period=5)

    assert [sig for sig in sent if sig != 0] == [signal.SIGTERM]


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
        assert is_running(os.getpid(), 4321) is True

    def test_huge_unlikely_pid_is_not_running(self):
        assert is_running(2**30, 4321) is False

    def test_permission_error_from_kill_is_treated_as_running(self, monkeypatch):
        def fake_kill(pid: int, sig: int) -> None:
            raise PermissionError("not permitted to signal this pid")

        monkeypatch.setattr(process_module.os, "kill", fake_kill)

        assert is_running(999, 4321) is True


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
