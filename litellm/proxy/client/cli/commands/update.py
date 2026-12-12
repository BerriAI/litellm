"""`lite update`, the update notice, and the daily background upgrade of an unpinned uv tool install."""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import click
import requests
import tomlkit
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from tomlkit.exceptions import TOMLKitError

from litellm._version import version as litellm_version
from litellm.litellm_core_utils.private_json import ensure_private_dir, write_private_json

from .config import auto_update_enabled

CHECK_INTERVAL_SECONDS: Final = 24 * 60 * 60
PYPI_URL: Final = "https://pypi.org/pypi/litellm/json"
UPGRADE_TIMEOUT_SECONDS: Final = 600
BACKGROUND_MODULE: Final = "litellm.proxy.client.cli.commands.update"
MANUAL_UPGRADE_HELP: Final = (
    "lite only upgrades itself when it was installed as an unpinned uv tool, and this install is not one. "
    "Upgrade it the way you installed it, for example `pip install --upgrade 'litellm[cli]'`, or reinstall with "
    "`curl -fsSL https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/scripts/install-cli.sh | sh`"
)


class UpdateState(BaseModel):
    model_config = ConfigDict(frozen=True)

    checked_at: float = 0
    latest_version: str | None = None


class _ToolReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    requirements: tuple[Mapping[str, object], ...] = ()


class _Receipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool: _ToolReceipt = _ToolReceipt()


class _PyPIInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: str
    yanked: bool = False


class _PyPIProject(BaseModel):
    model_config = ConfigDict(frozen=True)

    info: _PyPIInfo


_OBJECT: Final = TypeAdapter(object)


def update_state_path() -> Path:
    return Path.home() / ".litellm" / "update_check.json"


def read_state(path: Path) -> UpdateState:
    try:
        return UpdateState.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return UpdateState()


def write_state(path: Path, state: UpdateState) -> None:
    ensure_private_dir(path.parent)
    write_private_json(str(path), state.model_dump())


def newer_version(installed: str, latest: str | None) -> str | None:
    """`latest` when it is a stable release above `installed`, so a dev or rc build is never offered a downgrade"""
    try:
        return latest if latest is not None and Version(latest) > Version(installed) else None
    except InvalidVersion:
        return None


def is_unpinned_uv_tool(receipt: str) -> bool:
    """Whether a uv tool receipt installs litellm from the index with no version, git, url or path pin"""
    try:
        parsed: Final = _Receipt.model_validate(_OBJECT.validate_python(tomlkit.parse(receipt).unwrap()))
    except (TOMLKitError, ValidationError):
        return False
    return any(
        requirement.get("name") == "litellm" and set(requirement) <= {"name", "extras"}
        for requirement in parsed.tool.requirements
    )


def upgrade_command(prefix: Path, which: Callable[[str], str | None] = shutil.which) -> tuple[str, ...] | None:
    """The uv command that upgrades this install, or None when it is not ours to change"""
    try:
        receipt: Final = (prefix / "uv-receipt.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    uv: Final = which("uv") or which(str(Path.home() / ".local" / "bin" / "uv"))
    return (uv, "tool", "upgrade", "litellm") if uv is not None and is_unpinned_uv_tool(receipt) else None


def latest_stable_version(project: object) -> str | None:
    try:
        info: Final = _PyPIProject.model_validate(project).info
    except ValidationError:
        return None
    return None if info.yanked else info.version


def _fetch_latest_version() -> str | None:
    try:
        return latest_stable_version(_OBJECT.validate_python(requests.get(PYPI_URL, timeout=10).json()))
    except (requests.RequestException, ValueError):
        return None


def package_manager_env(environ: Mapping[str, str]) -> Mapping[str, str]:
    """The environment for uv, without the proxy credentials `lite` reads from it"""
    return {name: value for name, value in environ.items() if not name.startswith("LITELLM_")}


def _spawn_background_update() -> None:
    subprocess.Popen(
        (sys.executable, "-m", BACKGROUND_MODULE),
        env=package_manager_env(os.environ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _run_quietly(command: tuple[str, ...]) -> None:
    subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=UPGRADE_TIMEOUT_SECONDS,
        check=False,
    )


def notify_and_schedule_update(
    invoked_subcommand: str | None,
    *,
    interactive: bool,
    environ: Mapping[str, str],
    now: float,
    state_path: Path,
    installed: str = litellm_version,
    spawn: Callable[[], None] = _spawn_background_update,
    notify: Callable[[str], None] = lambda message: click.secho(message, fg="yellow", err=True),
) -> None:
    """On an interactive launch, say when a newer `lite` exists and start at most one background check a day"""
    if invoked_subcommand == "update" or not interactive or environ.get("CI"):
        return
    state: Final = read_state(state_path)
    newer: Final = newer_version(installed, state.latest_version)
    if newer is not None:
        notify(f"lite {newer} is available (you have {installed}). Run `lite update` to upgrade.")
    if now - state.checked_at < CHECK_INTERVAL_SECONDS:
        return
    try:
        write_state(state_path, state.model_copy(update={"checked_at": now}))
        spawn()
    except OSError:
        return


def background_update(
    *,
    state_path: Path,
    prefix: Path,
    auto_update: bool,
    installed: str = litellm_version,
    fetch_latest: Callable[[], str | None] = _fetch_latest_version,
    run: Callable[[tuple[str, ...]], None] = _run_quietly,
    which: Callable[[str], str | None] = shutil.which,
) -> None:
    """Record the latest release, then upgrade an unpinned uv tool install when one is newer"""
    latest: Final = fetch_latest()
    if latest is None:
        return
    write_state(state_path, read_state(state_path).model_copy(update={"latest_version": latest}))
    command: Final = upgrade_command(prefix, which) if auto_update else None
    if command is not None and newer_version(installed, latest) is not None:
        run(command)


@click.command()
def update() -> None:
    """Upgrade lite to the latest release"""
    command: Final = upgrade_command(Path(sys.prefix))
    if command is None:
        raise click.ClickException(MANUAL_UPGRADE_HELP)
    sys.exit(subprocess.run(command, env=package_manager_env(os.environ), check=False).returncode)


def launch_hook(invoked_subcommand: str | None) -> None:
    notify_and_schedule_update(
        invoked_subcommand,
        interactive=sys.stdin.isatty() and sys.stderr.isatty(),
        environ=os.environ,
        now=time.time(),
        state_path=update_state_path(),
    )


if __name__ == "__main__":
    background_update(state_path=update_state_path(), prefix=Path(sys.prefix), auto_update=auto_update_enabled())
