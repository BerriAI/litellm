import contextlib
import os
import pwd
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

SANDBOX_PATH: Final = "/usr/local/bin:/usr/bin:/bin"
ONE_RUN_AS_A_USER_AT_A_TIME: Final = threading.Lock()


@dataclass(frozen=True, slots=True)
class Finished:
    exit_code: int
    output: str


@dataclass(frozen=True, slots=True)
class TimedOut:
    output: str


Run = Finished | TimedOut


def sandbox_env(user: str | None) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", SANDBOX_PATH),
        "HOME": pwd.getpwnam(user).pw_dir if user else os.environ.get("HOME", "/tmp"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _launch(user: str | None, command: tuple[str, ...], cwd: Path) -> tuple[str, ...]:
    if user is None:
        return command
    variables: Final = tuple(f"{name}={value}" for name, value in sandbox_env(user).items())
    return ("sudo", "-n", "-u", user, "--", "env", "-i", f"--chdir={cwd}", *variables, *command)


def _stop_everything(process: subprocess.Popen[bytes], user: str | None) -> None:
    if user is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        subprocess.run(("sudo", "-n", "-u", user, "--", "kill", "-KILL", "--", "-1"), check=False)
    process.wait()


def run_isolated(
    command: tuple[str, ...], cwd: Path, user: str | None, timeout_seconds: float, stdout: IO[bytes] | None = None
) -> int | None:
    with contextlib.nullcontext() if user is None else ONE_RUN_AS_A_USER_AT_A_TIME:
        process: Final = subprocess.Popen(
            _launch(user, command, cwd),
            cwd=cwd if user is None else Path("/"),
            env=sandbox_env(None),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=None if stdout is None else subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            return None
        finally:
            _stop_everything(process, user)


def run_captured(command: tuple[str, ...], cwd: Path, user: str | None, timeout_seconds: float) -> Run:
    with tempfile.TemporaryFile() as log:
        exit_code: Final = run_isolated(command, cwd, user, timeout_seconds, log)
        log.seek(0)
        output: Final = log.read().decode(errors="replace")
    return TimedOut(output=output) if exit_code is None else Finished(exit_code=exit_code, output=output)
