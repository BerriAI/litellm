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
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal

import click
import requests
from dotenv.main import DotEnv
from pydantic import Field, TypeAdapter, ValidationError

from ..up import UpError, secure_create

AUTOROUTE_DIR: Final = Path.home() / ".litellm" / "autorouter"
CONFIG_PATH: Final = AUTOROUTE_DIR / "config.yaml"
LOG_PATH: Final = AUTOROUTE_DIR / "proxy.log"
PID_RECORD_PATH: Final = AUTOROUTE_DIR / "proxy.pid.json"


class ProcessLaunchError(Exception):
    """Raised when the ephemeral proxy subprocess fails to come up healthy."""


@dataclass(frozen=True, slots=True)
class PidRecord:
    """No proxy lite launched has a pid of 1 or below, and on Linux signalling the group of pid 1 signals every process
    the user owns, since killpg(1) is kill(-1). A pid past the C int range makes os.getsid raise OverflowError."""

    pid: Annotated[int, Field(gt=1, le=2_147_483_647)]
    port: Annotated[int, Field(ge=1, le=65535)]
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
_STARTS_OWN_SESSION: Final = os.name != "nt"


def is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


_PATH_SETTINGS: Final = frozenset(
    (
        "SSL_CERT_FILE",
        "SSL_CERTIFICATE",
        "SSL_CERTFILE_PATH",
        "SSL_KEYFILE_PATH",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "AWS_CA_BUNDLE",
        "REDIS_SSL_CA_CERTS",
        "REDIS_SSL_CERTFILE",
        "REDIS_SSL_KEYFILE",
        "REDIS_GCP_SSL_CA_CERTS",
        "DATABASE_SSLROOTCERT",
        "OTEL_EXPORTER_OTLP_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_METRICS_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_CLIENT_KEY",
        "OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_TRACES_CLIENT_KEY",
        "OTEL_EXPORTER_OTLP_METRICS_CLIENT_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_METRICS_CLIENT_KEY",
        "OTEL_EXPORTER_OTLP_LOGS_CLIENT_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_API_CERTIFICATE_CONFIG",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "AZURE_CERTIFICATE_PATH",
        "AZURE_FEDERATED_TOKEN_FILE",
        "AZURE_CLIENT_CERTIFICATE_PATH",
        "CLOUDSDK_CONFIG",
        "CLOUDSDK_CONTEXT_AWARE_CERTIFICATE_CONFIG_FILE_PATH",
        "OCI_KEY_FILE",
        "AICORE_CONFIG",
        "AICORE_HOME",
        "AICORE_CERT_FILE_PATH",
        "AICORE_KEY_FILE_PATH",
        "HCP_VAULT_CLIENT_CERT",
        "HCP_VAULT_CLIENT_KEY",
        "CYBERARK_CLIENT_CERT",
        "CYBERARK_CLIENT_KEY",
        "CHATGPT_TOKEN_DIR",
        "GITHUB_COPILOT_TOKEN_DIR",
        "XAI_OAUTH_TOKEN_DIR",
        "CONFIG_FILE_PATH",
        "LITELLM_UI_PATH",
        "LITELLM_ASSETS_PATH",
        "LITELLM_MIGRATION_DIR",
        "PRISMA_CLI_PATH",
        "PRISMA_SCHEMA_PATH",
        "PROMETHEUS_MULTIPROC_DIR",
        "CUSTOM_TIKTOKEN_CACHE_DIR",
        "MCP_NPM_CACHE_DIR",
        "NPM_CONFIG_CACHE",
        "NETRC",
        "SSLKEYLOGFILE",
        "HF_HOME",
    )
)
_PATH_LIST_SETTINGS: Final = frozenset(("SSL_CERT_DIR", "AWS_DATA_PATH", "PYTHONPATH"))
_PATH_OR_VALUE_SETTINGS: Final = frozenset(
    (
        "SSL_VERIFY",
        "VERTEX_CREDENTIALS",
        "VERTEXAI_CREDENTIALS",
        "DEFAULT_GOOGLE_APPLICATION_CREDENTIALS",
        "GCS_PATH_SERVICE_ACCOUNT",
        "FOCUS_GCS_PATH_SERVICE_ACCOUNT",
        "UI_LOGO_PATH",
        "UI_LOGO_PATH_DARK",
    )
)


def _anchor(start_folder: Path, value: str) -> str:
    return value if not value or value.startswith(("~", "$", "%")) else str(start_folder / value)


def _anchor_relative_path(start_folder: Path, name: str, value: str) -> str:
    if name in _PATH_LIST_SETTINGS:
        return os.pathsep.join(_anchor(start_folder, entry) for entry in value.split(os.pathsep))
    if name in _PATH_SETTINGS or (name in _PATH_OR_VALUE_SETTINGS and os.path.exists(_anchor(start_folder, value))):
        return _anchor(start_folder, value)
    return value


def _start_folder() -> Path | None:
    try:
        return Path.cwd()
    except FileNotFoundError:
        return None


def _holds_dotenv(folder: Path) -> bool:
    dotenv_path: Final = folder / ".env"
    return dotenv_path.is_file() or dotenv_path.is_fifo()


def _search_reaches_home_dotenv(start_folder: Path) -> bool:
    nearest: Final = next(
        (folder / ".env" for folder in (start_folder, *start_folder.parents) if _holds_dotenv(folder)), None
    )
    return nearest is not None and nearest.resolve() == (Path.home() / ".env").resolve()


_DOTENV_DISABLED_VALUES: Final = frozenset(("1", "true", "t", "yes", "y"))
_PROCESS_START_PREFIXES: Final = ("PYTHON", "LC_", "LD_", "DYLD_", "MALLOC_")
_PROCESS_START_SETTINGS: Final = frozenset(("LANG", "LANGUAGE", "GLIBC_TUNABLES"))
_READ_AFTER_START_SETTINGS: Final = frozenset(("PYTHON_GC_THRESHOLD", "PYTHONASYNCIODEBUG", "PYTHONBREAKPOINT"))
_SLOW_DOTENV_NOTICE_SECONDS: Final = 3.0


def _read_home_dotenv() -> Mapping[str, str | None]:
    home_dotenv: Final = Path.home() / ".env"
    notice: Final = threading.Timer(
        _SLOW_DOTENV_NOTICE_SECONDS,
        click.echo,
        args=(
            f"Still reading {home_dotenv}. If it is a named pipe, start whatever serves it, or press Ctrl-C to stop.",
        ),
        kwargs={"err": True},
    )
    notice.start()
    try:
        return DotEnv(home_dotenv, override=False, encoding="utf-8").dict()
    except (OSError, UnicodeDecodeError) as error:
        raise click.ClickException(f"Could not read {home_dotenv}: {error}") from error
    finally:
        notice.cancel()


def _shapes_process_start(name: str) -> bool:
    return name not in _READ_AFTER_START_SETTINGS and (
        name in _PROCESS_START_SETTINGS or name.startswith(_PROCESS_START_PREFIXES)
    )


def _home_dotenv_settings(start_folder: Path) -> Mapping[str, str]:
    """The ``~/.env`` settings the proxy would have loaded from the caller's folder, minus the Python, locale, loader
    and allocator ones, which it loaded only after it had started and so never changed how it started."""
    if (
        os.getenv("LITELLM_MODE", "DEV") != "DEV"
        or os.getenv("PYTHON_DOTENV_DISABLED", "").casefold() in _DOTENV_DISABLED_VALUES
        or not _search_reaches_home_dotenv(start_folder)
    ):
        return MappingProxyType({})
    return MappingProxyType(
        {
            name: value
            for name, value in _read_home_dotenv().items()
            if value is not None and not _shapes_process_start(name)
        }
    )


def _proxy_environment(start_folder: Path | None) -> Mapping[str, str] | None:
    if start_folder is None:
        return None
    settings: Final = {**_home_dotenv_settings(start_folder), **os.environ}
    return MappingProxyType(
        {name: _anchor_relative_path(start_folder, name, value) for name, value in settings.items()}
    )


def launch_proxy(config_path: Path, port: int, log_path: Path) -> "subprocess.Popen[bytes]":
    """Starts the proxy in a folder lite owns, never the caller's, since ``python -m`` puts the working folder first on
    ``sys.path`` and the proxy also puts the folder two levels above it there, so both stay inside the log's folder.
    An empty ``.env`` there ends the proxy's upward ``.env`` search. When the search from the caller's folder would
    have reached ``~/.env``, lite hands its settings to the proxy without applying them to itself, and relative paths
    in the caller's settings, a relative ``config_path`` and a relative ``log_path`` still point into the caller's
    folder."""
    start_folder: Final = _start_folder()
    proxy_config_path: Final = config_path if start_folder is None else start_folder / config_path
    proxy_log_path: Final = log_path if start_folder is None else start_folder / log_path
    working_dir: Final = proxy_log_path.parent / "proxy" / "workdir"
    working_dir.mkdir(parents=True, exist_ok=True)
    (working_dir / ".env").write_text("")
    environment: Final = _proxy_environment(start_folder)
    with open(proxy_log_path, "w") as log_file:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "litellm.proxy.proxy_cli",
                "--config",
                str(proxy_config_path),
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
            ],
            cwd=working_dir,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=_STARTS_OWN_SESSION,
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
    except ValidationError as error:
        raise UpError(f"{resolved_path} {_what_is_wrong_with(error)}; cannot proceed safely.")


def _what_is_wrong_with(error: ValidationError) -> str:
    pid_errors: Final = frozenset(detail["type"] for detail in error.errors() if detail["loc"] == ("pid",))
    if "greater_than" in pid_errors:
        return "names a pid of 1 or below, which no proxy lite started can have"
    if "less_than_equal" in pid_errors:
        return "names a pid above 2147483647, which no process can have"
    return "contains invalid or unexpected JSON"


_STARTUP_SECONDS: Final = 60.0


def pid_record_is_fresh(path: Path | None = None) -> bool:
    """A record start wrote within the time its proxy gets to answer the health check, so its proxy may still be
    starting and not hold its port yet. A crashed session's record, or one an older lite wrote, is older than that."""
    resolved_path: Final = path if path is not None else PID_RECORD_PATH
    try:
        return time.time() - resolved_path.stat().st_mtime < _STARTUP_SECONDS
    except FileNotFoundError:
        return False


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


def _signal_proxy(pid: int, sig: int, *, whole_group: bool, refusal_means_exited: bool = False) -> None:
    """Signal the process group pid leads, so the proxy's workers get it even after the proxy itself died.

    A pid that leads no group (a proxy recorded before launch_proxy started its own session) is signalled alone.
    Once the proxy took this run's SIGTERM, a group macOS refuses with EPERM holds only exited processes, like the proxy
    a `lite autoroute start` in another terminal has not reaped yet, so it counts as gone. Before that, a refusal means
    a live process this user may not signal, so it stands.
    """
    if whole_group:
        try:
            os.killpg(pid, sig)
        except PermissionError as refused:
            if not refusal_means_exited:
                raise
            raise ProcessLookupError(refused.errno, "the proxy's process group holds no live process") from refused
        except ProcessLookupError:
            pass
        else:
            return
    os.kill(pid, sig)


def _responds(pid: int, *, whole_group: bool, refusal_means_exited: bool = False) -> bool:
    try:
        _signal_proxy(pid, 0, whole_group=whole_group, refusal_means_exited=refusal_means_exited)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_PROXY_MODULE: Final = "litellm.proxy.proxy_cli"


def _command_line(pid: int) -> str | None:
    """What a live process with this pid runs, or None when it is gone, a zombie, or the platform does not say, as macOS
    `ps` does for another account's process by showing only its name in parentheses."""
    if sys.platform.startswith("linux"):
        try:
            command: Final = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            return None
        return command.strip() or None
    if sys.platform != "darwin":
        return None
    try:
        shown: Final = subprocess.run(
            ["ps", "-o", "stat=,command=", "-p", str(pid)], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    state, _, listed = shown.stdout.strip().partition(" ")
    shown_command: Final = listed.strip()
    if shown.returncode != 0 or state.startswith("Z"):
        return None
    name_only: Final = shown_command.startswith("(") and shown_command.endswith(")")
    return None if name_only else shown_command or None


def _runs_the_proxy(pid: int, port: int) -> bool | None:
    command: Final = _command_line(pid)
    if command is None:
        return None
    return _PROXY_MODULE in command and f" --port {port} " in f" {command} "


def _answer_to_signal_zero(pid: int, port: int) -> Literal["gone", "refused", "alive"]:
    try:
        _signal_proxy(pid, 0, whole_group=_leads_proxy_session(pid, port))
    except ProcessLookupError:
        return "gone"
    except PermissionError:
        return "refused"
    return "alive"


def is_running(pid: int, port: int, *, starting: bool = False) -> bool:
    """A recorded pid counts as the proxy when its process runs the proxy on the recorded port, since a pid another
    process took after the proxy exited can still lead a session and find its port busy. Where the platform does not
    show the command, it counts only while the port is in use, or while a proxy this user may signal is still starting
    and has not bound it yet."""
    answer: Final = _answer_to_signal_zero(pid, port)
    if answer == "gone":
        return False
    runs_proxy: Final = _runs_the_proxy(pid, port)
    if runs_proxy is not None:
        return runs_proxy
    return (answer == "alive" and starting) or not is_port_available(port)


def _stop(running: Callable[[bool], bool], send: Callable[[int], None], grace_period: float) -> None:
    """The running callback is told whether this run's SIGTERM has already reached the proxy."""
    if not running(False):
        return
    send(signal.SIGTERM)
    deadline: Final = time.monotonic() + grace_period
    while time.monotonic() < deadline and running(True):
        time.sleep(0.2)
    if running(True):
        send(signal.SIGKILL)


def terminate(pid: int, port: int, grace_period: float = 5.0) -> None:
    """Terminate the proxy serving port and its workers by pid, escalating from SIGTERM to SIGKILL if needed."""
    whole_group: Final = _leads_proxy_session(pid, port)
    with contextlib.suppress(ProcessLookupError):
        _stop(
            lambda signalled: _responds(pid, whole_group=whole_group, refusal_means_exited=signalled),
            lambda sig: _signal_proxy(pid, sig, whole_group=whole_group, refusal_means_exited=sig != signal.SIGTERM),
            grace_period,
        )


def _group_has_live_member(pgid: int) -> bool:
    """A group holding only exited processes counts as empty, since macOS refuses a signal to it with EPERM."""
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _launched_proxy_running(process: "subprocess.Popen[bytes]") -> bool:
    return process.poll() is None or (_STARTS_OWN_SESSION and _group_has_live_member(process.pid))


def _signal_launched_proxy(process: "subprocess.Popen[bytes]", sig: int) -> None:
    if not _STARTS_OWN_SESSION:
        process.send_signal(sig)
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, sig)


def stop_launched_proxy(process: "subprocess.Popen[bytes]", grace_period: float = 5.0) -> None:
    """Stop the proxy launch_proxy started and its workers, escalating from SIGTERM to SIGKILL if needed.

    Polling reaps the proxy as soon as it exits. Until then its group holds its zombie, which Linux keeps accepting
    signals for, so the wait ran out the whole grace period, and which macOS answers with EPERM.
    """
    _stop(
        lambda _signalled: _launched_proxy_running(process),
        lambda sig: _signal_launched_proxy(process, sig),
        grace_period,
    )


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
    "pid_record_is_fresh",
    "poll_liveliness",
    "read_pid_record",
    "secure_create",
    "stop_launched_proxy",
    "stream_log",
    "terminate",
    "write_pid_record",
]
