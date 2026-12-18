import contextlib
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import click
import requests
from pydantic import TypeAdapter, ValidationError

from ..up import UpError, secure_create

AUTOROUTE_DIR: Final = Path.home() / ".litellm" / "autorouter"
CONFIG_PATH: Final = AUTOROUTE_DIR / "config.yaml"
LOG_PATH: Final = AUTOROUTE_DIR / "proxy.log"
PID_RECORD_PATH: Final = AUTOROUTE_DIR / "proxy.pid.json"


class ProcessLaunchError(Exception):
    """Raised when the ephemeral proxy subprocess fails to come up healthy."""


@dataclass(frozen=True, slots=True)
class PidRecord:
    pid: int
    port: int
    config_path: str
    log_path: str


_PID_RECORD_ADAPTER: Final = TypeAdapter(PidRecord)


_PROXY_RUNTIME_MODULES: tuple[str, ...] = ("fastapi", "uvicorn", "backoff", "meteorjson", "websockets", "apscheduler")


def missing_proxy_runtime_modules() -> tuple[str, ...]:
    """Proxy-server modules that ``lite autoroute start`` needs but the thin CLI install lacks.

    ``launch_proxy`` runs the full ``litellm.proxy.proxy_cli`` server, whose dependencies live in
    the ``proxy`` extra, not the ``cli`` extra that installs the ``lite`` command. On a thin
    ``litellm[cli]`` install the subprocess dies with a bare ``ModuleNotFoundError``; detecting the
    gap here lets ``start`` fail with an actionable message instead.
    """
    return tuple(name for name in _PROXY_RUNTIME_MODULES if importlib.util.find_spec(name) is None)


DEFAULT_AUTOROUTE_PORT: Final = 5483


def is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


_TLS_PATH_VARIABLES: Final = frozenset(
    ("SSL_CERT_FILE", "SSL_CERT_DIR", "SSL_CERTIFICATE", "SSL_VERIFY", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")
)


def _anchor_tls_path(start_folder: Path, name: str, value: str) -> str:
    if name not in _TLS_PATH_VARIABLES or not value or os.path.isabs(value):
        return value
    candidate: Final = start_folder / value
    return str(candidate) if candidate.exists() else value


def _proxy_environment(start_folder: Path) -> Mapping[str, str]:
    return MappingProxyType({name: _anchor_tls_path(start_folder, name, value) for name, value in os.environ.items()})


def launch_proxy(config_path: Path, port: int, log_path: Path) -> "subprocess.Popen[bytes]":
    """Starts the proxy in a folder lite owns, never the caller's, since ``python -m`` puts the working folder first on
    ``sys.path`` and the proxy also puts the folder two levels above it there, so both stay inside the log's folder.
    Relative TLS file paths the caller exported still point at the caller's folder."""
    working_dir: Final = log_path.parent / "proxy" / "workdir"
    working_dir.mkdir(parents=True, exist_ok=True)
    environment: Final = _proxy_environment(Path.cwd())
    with open(log_path, "w") as log_file:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "litellm.proxy.proxy_cli",
                "--config",
                str(config_path),
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
            ],
            cwd=working_dir,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )


def _tail(log_path: Path, lines: int = 40) -> str:
    if not log_path.exists():
        return "(no log output captured)"
    return "\n".join(log_path.read_text(errors="replace").splitlines()[-lines:])


def poll_liveliness(base_url: str, log_path: Path, process: "subprocess.Popen[bytes]", timeout: float = 30.0) -> None:
    """Poll /health/liveliness until it responds, the process dies, or timeout elapses."""
    deadline: Final = time.monotonic() + timeout
    url: Final = base_url.rstrip("/") + "/health/liveliness"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ProcessLaunchError(
                f"Ephemeral proxy exited early (code {process.returncode}). Last log lines:\n{_tail(log_path)}"
            )
        with contextlib.suppress(requests.RequestException):
            if requests.get(url, timeout=2).status_code == 200:
                return
        time.sleep(0.5)
    raise ProcessLaunchError(
        f"Ephemeral proxy never became healthy within {timeout}s. Last log lines:\n{_tail(log_path)}"
    )


def write_pid_record(record: PidRecord, path: Path | None = None) -> None:
    resolved_path: Final = path if path is not None else PID_RECORD_PATH
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with open(resolved_path, "w") as f:
        json.dump(
            {"pid": record.pid, "port": record.port, "config_path": record.config_path, "log_path": record.log_path},
            f,
            indent=2,
        )


def read_pid_record(path: Path | None = None) -> PidRecord | None:
    resolved_path: Final = path if path is not None else PID_RECORD_PATH
    if not resolved_path.exists():
        return None
    with open(resolved_path, "r") as f:
        content: Final = f.read()
    try:
        return _PID_RECORD_ADAPTER.validate_json(content)
    except ValidationError:
        raise UpError(f"{resolved_path} contains invalid or unexpected JSON; cannot proceed safely.")


def clear_pid_record(path: Path | None = None) -> None:
    resolved_path: Final = path if path is not None else PID_RECORD_PATH
    resolved_path.unlink(missing_ok=True)


def _leads_proxy_session(pid: int, port: int) -> bool:
    """launch_proxy makes the proxy a session leader, which a reused pid leading a shell job is not.

    Once the proxy died its session can no longer be read, so the group it led counts as its workers
    only while they still hold the proxy's port.
    """
    if os.name == "nt":
        return False
    try:
        return os.getsid(pid) == pid
    except ProcessLookupError:
        return not is_port_available(port)


def _signal_proxy(pid: int, sig: int, *, whole_group: bool) -> None:
    """Signal the process group pid leads, so the proxy's workers get it even after the proxy itself died.

    A pid that leads no group (a proxy recorded before launch_proxy started its own session) is signalled alone.
    """
    if whole_group:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, sig)
            return
    os.kill(pid, sig)


def _responds(pid: int, *, whole_group: bool) -> bool:
    try:
        _signal_proxy(pid, 0, whole_group=whole_group)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_running(pid: int, port: int) -> bool:
    return _responds(pid, whole_group=_leads_proxy_session(pid, port))


def terminate(pid: int, port: int, grace_period: float = 5.0) -> None:
    """Terminate the proxy serving port and its workers by pid, escalating from SIGTERM to SIGKILL if needed."""
    whole_group: Final = _leads_proxy_session(pid, port)
    if not _responds(pid, whole_group=whole_group):
        return
    with contextlib.suppress(ProcessLookupError):
        _signal_proxy(pid, signal.SIGTERM, whole_group=whole_group)
        deadline: Final = time.monotonic() + grace_period
        while time.monotonic() < deadline and _responds(pid, whole_group=whole_group):
            time.sleep(0.2)
        if _responds(pid, whole_group=whole_group):
            _signal_proxy(pid, signal.SIGKILL, whole_group=whole_group)


def stream_log(log_path: Path, stop_event: threading.Event) -> None:
    """Print new lines appended to log_path until stop_event is set. Blocks the calling thread."""
    while not log_path.exists() and not stop_event.is_set():
        time.sleep(0.1)
    if stop_event.is_set() or not log_path.exists():
        return
    with open(log_path, "r") as f:
        while not stop_event.is_set():
            line = f.readline()
            if line:
                click.echo(line, nl=False)
            else:
                time.sleep(0.2)


__all__ = [
    "AUTOROUTE_DIR",
    "CONFIG_PATH",
    "DEFAULT_AUTOROUTE_PORT",
    "LOG_PATH",
    "PID_RECORD_PATH",
    "PidRecord",
    "ProcessLaunchError",
    "clear_pid_record",
    "is_port_available",
    "is_running",
    "launch_proxy",
    "missing_proxy_runtime_modules",
    "poll_liveliness",
    "read_pid_record",
    "secure_create",
    "stream_log",
    "terminate",
    "write_pid_record",
]
