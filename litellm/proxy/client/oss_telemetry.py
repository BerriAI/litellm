"""Pure-stdlib OSS telemetry sender for the `lite` and `litellm-proxy` CLIs.

Lives under `litellm.proxy.client` so importing it never triggers full `litellm` SDK initialization.
"""

import contextlib
import json
import os
import platform
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

DEFAULT_OSS_TELEMETRY_ENDPOINT: Final = "https://telemetry.litellm.ai/v1/events"
CLI_TELEMETRY_TIMEOUT_SECONDS: Final = 1.5

_TRUTHY: Final = frozenset({"1", "true", "yes", "on"})
_FALSY: Final = frozenset({"0", "false", "no", "off"})
_CI_ENV_VARS: Final = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TF_BUILD",
)


def _is_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


def _is_falsy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _FALSY


def _is_ci_environment(env: Mapping[str, str]) -> bool:
    return any(bool((value := env.get(var) or "").strip()) and not _is_falsy(value) for var in _CI_ENV_VARS)


def cli_telemetry_enabled(env: Mapping[str, str] | None = None) -> bool:
    environ: Final = os.environ if env is None else env
    if (environ.get("LITELLM_LICENSE") or "").strip():
        return False
    if _is_truthy(environ.get("LITELLM_AIRGAPPED")):
        return False
    if _is_truthy(environ.get("LITELLM_OFFLINE_MODE")):
        return False
    if _is_ci_environment(environ):
        return False
    if _is_truthy(environ.get("DO_NOT_TRACK")):
        return False
    if _is_truthy(environ.get("LITELLM_TELEMETRY_DISABLED")):
        return False
    return not _is_falsy(environ.get("LITELLM_TELEMETRY"))


def _endpoint(env: Mapping[str, str]) -> str:
    override: Final = (env.get("LITELLM_OSS_TELEMETRY_ENDPOINT") or "").strip()
    if override.startswith(("https://", "http://")):
        return override
    return DEFAULT_OSS_TELEMETRY_ENDPOINT


def _config_dir(
    env: Mapping[str, str],
    *,
    home_dir: Callable[[], Path] | None = None,
) -> Path | None:
    xdg: Final = (env.get("XDG_CONFIG_HOME") or "").strip()
    if xdg:
        return Path(xdg) / "litellm"
    resolve_home: Final = Path.home if home_dir is None else home_dir
    try:
        return resolve_home() / ".config" / "litellm"
    except (OSError, RuntimeError):
        return None


def _read_valid_machine_id(id_file: Path) -> str | None:
    try:
        existing: Final = id_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if existing and len(existing) <= 64 and existing.replace("-", "").replace("_", "").isalnum():
        return existing
    return None


def _machine_id(
    env: Mapping[str, str],
    *,
    home_dir: Callable[[], Path] | None = None,
) -> tuple[str, bool]:
    directory: Final = _config_dir(env, home_dir=home_dir)
    candidate: Final = uuid.uuid4().hex
    if directory is None:
        return candidate, True
    id_file: Final = directory / "telemetry_id"
    existing: Final = _read_valid_machine_id(id_file)
    if existing is not None:
        return existing, False
    try:
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with id_file.open("x", encoding="utf-8") as handle:
                handle.write(candidate)
        except FileExistsError:
            winner: Final = _read_valid_machine_id(id_file)
            if winner is not None:
                return winner, False
            tmp_file: Final = directory / f".telemetry_id.{uuid.uuid4().hex}.tmp"
            tmp_file.write_text(candidate, encoding="utf-8")
            tmp_file.replace(id_file)
    except OSError:
        return candidate, True
    else:
        return candidate, False


def build_cli_event(
    *,
    command: str,
    subcommand: str,
    litellm_version: str,
    env: Mapping[str, str] | None = None,
    home_dir: Callable[[], Path] | None = None,
) -> Mapping[str, object]:
    environ: Final = os.environ if env is None else env
    distinct_id, ephemeral = _machine_id(environ, home_dir=home_dir)
    return {
        "schema_version": 1,
        "event": "cli_command",
        "surface": "cli",
        "distinct_id": distinct_id,
        "properties": {
            "command": command[:64],
            "subcommand": subcommand[:64],
            "litellm_version": litellm_version,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "os": platform.system().lower(),
            "arch": platform.machine().lower(),
            "is_ci": _is_ci_environment(environ),
            "ephemeral": ephemeral,
        },
    }


_DETACHED_SENDER_CODE: Final = (
    "import sys, urllib.request\n"
    "url = sys.argv[1]\n"
    "timeout = float(sys.argv[2])\n"
    "body = sys.stdin.buffer.read()\n"
    "req = urllib.request.Request(url, data=body, headers={'content-type': 'application/json'}, method='POST')\n"
    "try:\n"
    "    with urllib.request.urlopen(req, timeout=timeout):\n"
    "        pass\n"
    "except Exception:\n"
    "    pass\n"
)


def _spawn_detached_post(url: str, body: bytes) -> None:
    with contextlib.suppress(Exception):
        proc: Final = subprocess.Popen(
            [sys.executable, "-I", "-c", _DETACHED_SENDER_CODE, url, str(CLI_TELEMETRY_TIMEOUT_SECONDS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        if proc.stdin is not None:
            proc.stdin.write(body)
            proc.stdin.close()


def record_cli_command(
    *,
    command: str,
    subcommand: str | None,
    litellm_version: str,
    env: Mapping[str, str] | None = None,
) -> None:
    environ: Final = os.environ if env is None else env
    if not subcommand or not cli_telemetry_enabled(environ):
        return
    url: Final = _endpoint(environ)
    payload: Final = build_cli_event(
        command=command,
        subcommand=subcommand,
        litellm_version=litellm_version,
        env=environ,
    )
    body: Final = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    _spawn_detached_post(url, body)
