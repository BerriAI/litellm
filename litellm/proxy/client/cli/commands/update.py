"""`lite update`, the update notice, and the daily background upgrade of an unpinned `litellm[cli]` uv tool install."""

import errno
import hashlib
import importlib.metadata
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final, TextIO

import click
import requests
import tomlkit
from filelock import BaseFileLock, FileLock, Timeout
from packaging.utils import InvalidSdistFilename, InvalidWheelFilename, parse_sdist_filename, parse_wheel_filename
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from tomlkit.exceptions import TOMLKitError

from litellm._version import version as litellm_version
from litellm.litellm_core_utils.offline_mode import is_offline_mode
from litellm.litellm_core_utils.private_json import ensure_private_dir, write_private_json

from .config import auto_update_enabled

CHECK_INTERVAL_SECONDS: Final = 24 * 60 * 60
MIN_RELEASE_AGE: Final = timedelta(days=3)
PYPI_INDEX_URL: Final = "https://pypi.org/simple/litellm/"
RUNTIME_INDEX_URL: Final = "https://pypi.org/simple/litellm-runtime/"
PYPI_INDEX_JSON: Final = "application/vnd.pypi.simple.v1+json"
UPGRADE_TIMEOUT_SECONDS: Final = 600
COMPILE_TIMEOUT_SECONDS: Final = 600
TIMED_OUT_RETURNCODE: Final = 124
BACKGROUND_MODULE: Final = "litellm.proxy.client.cli.commands.update"
UPGRADE_LOCK_NAME: Final = "upgrade.lock"
UV_LOCK_TIMEOUT_SECONDS: Final = 300
UV_LOCK_CONTENTION_ERRNOS: Final = frozenset((errno.EAGAIN, errno.EWOULDBLOCK))
FILELOCK_CONTENTION_ERRNOS: Final = frozenset((errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES))
FLOCK_UNSUPPORTED_ERRNOS: Final = frozenset((errno.ENOSYS, errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOTSUP))
UNPINNED_REQUIREMENT_KEYS: Final = frozenset(("name", "extras"))
RELEASE_CHECK_SWITCH: Final = "LITELLM_DISABLE_LATEST_RELEASE_CHECK"
MANUAL_UPGRADE_HINT: Final = (
    "Upgrade it the way you installed it, for example `pip install --upgrade 'litellm[cli]'` or `pipx upgrade litellm`"
)
UV_TOOL_UPGRADE_HINT: Final = "Upgrade it with `uv tool upgrade litellm`, which keeps its extras and any version pin"
NOT_SELF_UPGRADING: Final = (
    "lite only upgrades itself on macOS and Linux when it was installed as an unpinned `litellm[cli]` uv tool, "
    "and this install is not one"
)
REINSTALL_HINT: Final = (
    "or reinstall with "
    "`curl -fsSL https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/scripts/install-cli.sh | sh`"
)
ROOT_UPGRADE_REFUSAL: Final = (
    "lite does not upgrade another user's install as root, since that user's later upgrades cannot replace the "
    "root-owned files it would leave. Run `lite update` without sudo"
)
UPGRADE_STILL_RUNNING: Final = (
    f"Another lite upgrade has been running for over {UPGRADE_TIMEOUT_SECONDS // 60} minutes and is still going, "
    "try again later"
)


class UpdateState(BaseModel):
    model_config = ConfigDict(frozen=True)

    checked_at: float = 0
    latest_version: str | None = None


class _ToolReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    requirements: tuple[Mapping[str, object], ...] = ()
    entrypoints: tuple[Mapping[str, object], ...] = ()


class _Receipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool: _ToolReceipt = _ToolReceipt()


class _IndexFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    filename: str
    upload_time: datetime | None = Field(default=None, alias="upload-time")
    yanked: bool | str = False


class _ProjectIndex(BaseModel):
    model_config = ConfigDict(frozen=True)

    files: tuple[_IndexFile, ...]


_OBJECT: Final = TypeAdapter(object)


def lite_state_dir() -> Path:
    return Path.home() / ".litellm"


def flock_only_lock(path: str, timeout: float) -> BaseFileLock:
    """Where `flock` is unsupported, filelock would hold the file as a marker it writes and removes, which counts a
    lock file an earlier run left there as held forever, so lite's own locks raise there instead and lite goes on
    without them. The `cli` extra keeps filelock on releases that honor the option or never fall back"""
    return FileLock(path, timeout=timeout, mode=0o600, fallback_to_soft=False)


def upgrade_lock(state_dir: Path, timeout: float = UPGRADE_TIMEOUT_SECONDS) -> BaseFileLock:
    """Held while uv replaces this install's files and while `lite autoroute start` or `lite --local` boots a proxy
    from them"""
    ensure_private_dir(state_dir)
    return flock_only_lock(str(state_dir / UPGRADE_LOCK_NAME), timeout)


def acquire_upgrade_lock(lock: BaseFileLock, announcement: str) -> None:
    try:
        _acquire_announcing_any_wait(lock, announcement)
    except Timeout:
        raise click.ClickException(UPGRADE_STILL_RUNNING)
    except OSError as e:
        if e.errno not in FLOCK_UNSUPPORTED_ERRNOS:
            raise click.ClickException(unusable_upgrade_lock_help(lock, e))
    except NotImplementedError:
        return


def _acquire_announcing_any_wait(lock: BaseFileLock, announcement: str) -> None:
    try:
        lock.acquire(timeout=0)
    except Timeout:
        click.echo(announcement, err=True)
        lock.acquire()


def unusable_upgrade_lock_help(lock: BaseFileLock, error: OSError) -> str:
    """For an upgrade lock lite cannot open, such as one a `sudo lite` run left behind owned by root"""
    return (
        f"lite cannot open its upgrade lock {lock.lock_file} ({error.strerror}). "
        f"If `sudo lite` created it, remove it with `sudo rm {lock.lock_file}` and try again"
    )


def _install_folders(prefix: Path) -> Iterator[Path]:
    yield prefix
    for top, names, _ in os.walk(prefix):
        yield from (Path(top, name) for name in names if not Path(top, name).is_symlink())


def folder_the_user_cannot_change(prefix: Path) -> Path | None:
    """A folder in the install the user cannot change, such as a `__pycache__` an older `sudo lite` left owned by root.
    uv stops partway through an upgrade that has to replace one, which can leave a package or lite itself removed"""
    return next((folder for folder in _install_folders(prefix) if not os.access(folder, os.W_OK | os.X_OK)), None)


def unchangeable_install_help(prefix: Path, folder: Path) -> str:
    return (
        f"lite cannot upgrade, since {folder} in its install belongs to another user, for example after `sudo lite`. "
        f'Run `sudo chown -R "$(id -un)" {prefix}` and then `lite update` again'
    )


def update_state_path(prefix: Path) -> Path:
    """Each install keeps its own daily check, so a pip `lite` that runs first never uses up the check of an
    install-script `lite` in the same home folder"""
    return lite_state_dir() / f"update_check_{hashlib.sha256(str(prefix).encode()).hexdigest()}.json"


def installed_version() -> str | None:
    """The litellm version installed on disk now, which differs from the running one once an upgrade replaced it"""
    try:
        return importlib.metadata.version("litellm")
    except importlib.metadata.PackageNotFoundError:
        return None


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


def uv_receipt(prefix: Path) -> str:
    """The receipt uv keeps in a tool's environment, empty for any other install"""
    try:
        return (prefix / "uv-receipt.toml").read_text(encoding="utf-8")
    except OSError:
        return ""


def _parse_receipt(receipt: str) -> _ToolReceipt:
    try:
        return _Receipt.model_validate(_OBJECT.validate_python(tomlkit.parse(receipt).unwrap())).tool
    except (TOMLKitError, ValidationError):
        return _ToolReceipt()


def _litellm_requirements(receipt: str) -> tuple[Mapping[str, object], ...]:
    return tuple(
        requirement for requirement in _parse_receipt(receipt).requirements if requirement.get("name") == "litellm"
    )


def _lite_executable_dir(receipt: str) -> str | None:
    install_paths: Final = tuple(
        entrypoint.get("install-path")
        for entrypoint in _parse_receipt(receipt).entrypoints
        if entrypoint.get("name") == "lite"
    )
    match install_paths:
        case (str() as install_path, *_):
            return str(Path(install_path).parent)
        case _:
            return None


def is_unpinned_uv_tool(receipt: str) -> bool:
    """Whether a uv tool receipt installs `litellm[cli]` from the index with no version, git, url or path pin"""
    return any(
        dict(requirement) == {"name": "litellm", "extras": ["cli"]} for requirement in _litellm_requirements(receipt)
    )


def is_pinned_uv_tool(receipt: str) -> bool:
    """Whether a uv tool receipt holds litellm to a version, git, url or path the user chose"""
    return any(
        not frozenset(requirement) <= UNPINNED_REQUIREMENT_KEYS for requirement in _litellm_requirements(receipt)
    )


def manual_upgrade_hint(prefix: Path) -> str:
    """How to upgrade an install lite does not upgrade itself. A uv tool keeps its extras and pin through
    `uv tool upgrade`, which reinstalling `litellm[cli]` would drop"""
    return UV_TOOL_UPGRADE_HINT if uv_receipt(prefix) else MANUAL_UPGRADE_HINT


def manual_upgrade_help(prefix: Path) -> str:
    if uv_receipt(prefix):
        return f"{NOT_SELF_UPGRADING}. {UV_TOOL_UPGRADE_HINT}"
    return f"{NOT_SELF_UPGRADING}. {MANUAL_UPGRADE_HINT}, {REINSTALL_HINT}"


def upgrade_command(
    prefix: Path, which: Callable[[str], str | None] = shutil.which, platform: str = sys.platform
) -> tuple[str, ...] | None:
    """The uv command that upgrades this install, or None when it is not ours to change. Windows cannot replace
    files a running lite holds open, so it is never upgraded from inside lite"""
    if platform == "win32" or not is_unpinned_uv_tool(uv_receipt(prefix)):
        return None
    uv: Final = which("uv") or which(str(Path.home() / ".local" / "bin" / "uv"))
    return None if uv is None else (uv, "tool", "upgrade", "litellm")


def _release_version(filename: str) -> Version | None:
    try:
        return parse_wheel_filename(filename)[1] if filename.endswith(".whl") else parse_sdist_filename(filename)[1]
    except (InvalidWheelFilename, InvalidSdistFilename):
        return None


def _settled_before(file: _IndexFile, cutoff: datetime) -> bool:
    return not file.yanked and file.upload_time is not None and file.upload_time <= cutoff


def _versioned_files(index: object) -> tuple[tuple[Version, _IndexFile], ...] | None:
    try:
        files: Final = _ProjectIndex.model_validate(index).files
    except ValidationError:
        return None
    named: Final = ((_release_version(file.filename), file) for file in files)
    return tuple((version, file) for version, file in named if version is not None)


def _unsettled(versioned: tuple[tuple[Version, _IndexFile], ...], cutoff: datetime) -> frozenset[Version]:
    return frozenset(version for version, file in versioned if not _settled_before(file, cutoff))


def newest_release_uploaded_before(index: object, runtime_index: object, cutoff: datetime) -> str | None:
    """The newest stable release whose files, and those of the litellm-runtime release of the same version that holds
    its compiled code, were all uploaded by `cutoff` and none yanked, read from PyPI's JSON indexes (PEP 691 with PEP
    700 upload times)"""
    versioned: Final = _versioned_files(index)
    runtime: Final = _versioned_files(runtime_index)
    if versioned is None or runtime is None:
        return None
    unsettled: Final = _unsettled(versioned, cutoff) | _unsettled(runtime, cutoff)
    stable: Final = frozenset(version for version, _ in versioned if not version.is_prerelease)
    candidates: Final = stable - unsettled
    return str(max(candidates)) if candidates else None


def _index_at(url: str) -> object:
    response: Final = requests.get(url, headers={"Accept": PYPI_INDEX_JSON}, timeout=10)
    return _OBJECT.validate_python(response.json())


def _fetch_newest_release_uploaded_before(cutoff: datetime) -> str | None:
    try:
        return newest_release_uploaded_before(_index_at(PYPI_INDEX_URL), _index_at(RUNTIME_INDEX_URL), cutoff)
    except (requests.RequestException, ValueError):
        return None


def upgrading_to(command: tuple[str, ...], version: str) -> tuple[str, ...]:
    """Upgrades to exactly `version` from whatever index uv uses, mirrors without upload times included, and writes no
    pin into the install's receipt, unlike uv's `--exclude-newer`, which a later plain upgrade would keep applying"""
    return (*command, "--upgrade-package", f"litellm=={version}")


def _without_proxy_credentials(environ: Mapping[str, str]) -> Mapping[str, str]:
    return {name: value for name, value in environ.items() if not name.startswith("LITELLM_")}


def package_manager_env(environ: Mapping[str, str], prefix: Path) -> Mapping[str, str]:
    """The environment for uv, pointed at the directories this install and its `lite` executable live in, since uv
    only reads them from `UV_TOOL_DIR` and `UV_TOOL_BIN_DIR`, and without the proxy credentials `lite` reads from it"""
    executable_dir: Final = _lite_executable_dir(uv_receipt(prefix))
    return {
        **_without_proxy_credentials(environ),
        "UV_TOOL_DIR": str(prefix.parent),
        **({} if executable_dir is None else {"UV_TOOL_BIN_DIR": executable_dir}),
    }


def spawn_background_update(
    working_dir: Path, popen: Callable[..., "subprocess.Popen[bytes]"] = subprocess.Popen
) -> "subprocess.Popen[bytes]":
    """Start the updater outside the caller's directory, since `-m` puts the working directory first on sys.path.
    Its plain import loads the SDK, which would download the model price list without the local-map setting. It keeps
    the folder `lite --local` records its proxies in, made absolute since it starts in another folder, so it sees one
    running there"""
    from .local_proxy import LOCAL_STATE_DIR_ENV_VAR

    local_state_dir: Final = os.environ.get(LOCAL_STATE_DIR_ENV_VAR, "").strip()
    return popen(
        (sys.executable, "-m", BACKGROUND_MODULE),
        cwd=working_dir,
        env={
            **_without_proxy_credentials(os.environ),
            **({LOCAL_STATE_DIR_ENV_VAR: str(Path(local_state_dir).resolve())} if local_state_dir else {}),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def run_quietly(
    command: tuple[str, ...], env: Mapping[str, str], cwd: Path | None = None, timeout: float | None = None
) -> int:
    """Runs the command in its own process group, so stopping it also stops the workers it started, such as the ones
    `compileall -j 0` leaves running when only its main process is killed"""
    process: Final = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        return process.wait(timeout)
    except subprocess.TimeoutExpired:
        return TIMED_OUT_RETURNCODE
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def compile_command(prefix: Path, environ: Mapping[str, str]) -> tuple[str, ...] | None:
    """Writes the bytecode Python would otherwise write on the first import after an upgrade, which can make that first
    proxy boot outlast `lite autoroute start`'s health wait. uv's own compile option is not used, since uv saves it in
    the install's receipt, where it overrides the user's `UV_COMPILE_BYTECODE` on every later upgrade. Like the background
    updater, it runs from lite's own directory, since `-m` puts the working directory first on sys.path"""
    if environ.get("PYTHONDONTWRITEBYTECODE"):
        return None
    site_packages: Final = sysconfig.get_path("purelib", vars={"base": str(prefix)})
    return (sys.executable, "-m", "compileall", "-q", "-j", "0", site_packages)


def claim_daily_check(state_path: Path, now: float) -> bool:
    """Record this launch as the day's check unless another launch already has, so only one updater starts"""
    ensure_private_dir(state_path.parent)
    try:
        with flock_only_lock(f"{state_path}.lock", 0):
            state: Final = read_state(state_path)
            if now - state.checked_at < CHECK_INTERVAL_SECONDS:
                return False
            write_state(state_path, state.model_copy(update={"checked_at": now}))
            return True
    except Timeout:
        return False


def effective_uid() -> int | None:
    return None if sys.platform == "win32" else os.geteuid()


def _path_owner(path: Path) -> int:
    return path.stat().st_uid


def root_runs_another_users_lite(
    prefix: Path, state_dir: Path, uid: int | None, owner: Callable[[Path], int] = _path_owner
) -> bool:
    """Whether root runs a user's lite, as `sudo lite` does wherever sudo keeps HOME. An upgrade or a daily check there
    would leave root-owned files in that user's install and `~/.litellm` that their later upgrades cannot replace"""
    if uid != 0:
        return False
    try:
        return owner(prefix) != 0 or owner(state_dir.parent) != 0
    except OSError:
        return True


def root_runs_this_lite_for_another_user() -> bool:
    return root_runs_another_users_lite(Path(sys.prefix), lite_state_dir(), effective_uid())


def _flock_now(fd: int) -> None:
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _taken_or_unlockable(fd: int, contention: frozenset[int]) -> bool:
    try:
        _flock_now(fd)
    except OSError as error:
        return error.errno not in contention
    return True


def _locked_within(fd: int, timeout: float, contention: frozenset[int]) -> bool:
    deadline: Final = time.monotonic() + timeout
    while not _taken_or_unlockable(fd, contention):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)
    return True


@contextmanager
def root_waits_on_the_users_upgrade_lock(
    announcement: str, timeout: float = UPGRADE_TIMEOUT_SECONDS
) -> Generator[None]:
    """For root running another user's lite, waits on the lock that user's upgrades take, opened without following a
    link and without creating, truncating or re-moding it, so nothing root-owned is left in their home. Goes on without
    it where they have none yet or it cannot be locked, since their upgrades cannot lock it there either"""
    try:
        fd: Final = os.open(lite_state_dir() / UPGRADE_LOCK_NAME, os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        yield
        return
    try:
        if not _locked_within(fd, 0, FILELOCK_CONTENTION_ERRNOS):
            click.echo(announcement, err=True)
            if not _locked_within(fd, timeout, FILELOCK_CONTENTION_ERRNOS):
                raise click.ClickException(UPGRADE_STILL_RUNNING)
        yield
    finally:
        os.close(fd)


@contextmanager
def no_upgrade_meanwhile(
    announcement: str,
    root_for_another_user: Callable[[], bool] = root_runs_this_lite_for_another_user,
    timeout: float = UPGRADE_TIMEOUT_SECONDS,
    make_lock: Callable[[Path, float], BaseFileLock] = upgrade_lock,
) -> Generator[None]:
    """Holds the upgrade lock so no upgrade replaces this install's files meanwhile, waiting out one already running.
    Where lite cannot write or lock that file, the upgrade cannot take it either, so this goes on without it rather than
    refuse to start"""
    if root_for_another_user():
        with root_waits_on_the_users_upgrade_lock(announcement, timeout):
            yield
        return
    try:
        lock: Final = make_lock(lite_state_dir(), timeout)
        _acquire_announcing_any_wait(lock, announcement)
    except Timeout:
        raise click.ClickException(UPGRADE_STILL_RUNNING)
    except (OSError, NotImplementedError):
        yield
        return
    try:
        yield
    finally:
        lock.release()


def _never_checks(environ: Mapping[str, str], prefix: Path, root_for_another_user: bool) -> bool:
    return any(
        (
            root_for_another_user,
            environ.get("CI"),
            environ.get(RELEASE_CHECK_SWITCH, "").strip().lower() == "true",
            is_offline_mode(),
            is_pinned_uv_tool(uv_receipt(prefix)),
        )
    )


def _start_daily_check(state: UpdateState, state_path: Path, now: float, spawn: Callable[[Path], object]) -> None:
    if now - state.checked_at < CHECK_INTERVAL_SECONDS:
        return
    try:
        if claim_daily_check(state_path, now):
            spawn(state_path.parent)
    except (OSError, NotImplementedError):
        return


def notify_and_schedule_update(
    invoked_subcommand: str | None,
    *,
    interactive: bool,
    environ: Mapping[str, str],
    now: float,
    state_path: Path,
    prefix: Path,
    root_for_another_user: bool,
    installed: str = litellm_version,
    which: Callable[[str], str | None] = shutil.which,
    after_command: Callable[[Callable[[], None]], object],
    spawn: Callable[[Path], object] = spawn_background_update,
    notify: Callable[[str], None] = lambda message: click.secho(message, fg="yellow", err=True),
) -> None:
    """On a launch from a terminal, say when a newer `lite` exists and start at most one background check a day.
    `lite login` loads more of lite once the user has signed in and `lite autoroute` boots a proxy from lite's files,
    so they start the check through `after_command` once they have finished, when a proxy left running holds the
    upgrade off"""
    if invoked_subcommand == "update" or not interactive or _never_checks(environ, prefix, root_for_another_user):
        return
    state: Final = read_state(state_path)
    newer: Final = newer_version(installed, state.latest_version)
    if newer is not None:
        how: Final = (
            "Run `lite update` to upgrade"
            if upgrade_command(prefix, which) is not None
            else manual_upgrade_hint(prefix)
        )
        notify(f"lite {newer} is available (you have {installed}). {how}.")
    if invoked_subcommand in ("autoroute", "login"):
        after_command(lambda: _start_daily_check(state, state_path, now, spawn))
        return
    _start_daily_check(state, state_path, now, spawn)


def schedule_update_check(
    *,
    environ: Mapping[str, str],
    now: float,
    state_path: Path,
    prefix: Path,
    root_for_another_user: bool,
    spawn: Callable[[Path], object] = spawn_background_update,
) -> None:
    """Start at most one background check a day from a launch no one watches, such as Claude Code's key helper"""
    if _never_checks(environ, prefix, root_for_another_user):
        return
    _start_daily_check(read_state(state_path), state_path, now, spawn)


def _upgrade_target(installed: str | None, latest: str | None) -> str | None:
    return None if installed is None else newer_version(installed, latest)


@contextmanager
def uv_tool_lock(prefix: Path, timeout: float = UV_LOCK_TIMEOUT_SECONDS) -> Generator[bool]:
    """Holds the `flock` uv itself takes on the tool folder's `.lock` while it changes any tool in it, the user's own
    `uv tool upgrade` included, on the file uv made, which this never creates, truncates or re-modes. Yields False when
    uv still holds it after `timeout`, uv's own default wait, and True once it is free or when the folder has no lock
    uv could take either"""
    if sys.platform == "win32":
        yield True
        return
    try:
        fd: Final = os.open(prefix.parent / ".lock", os.O_RDWR)
    except OSError:
        yield True
        return
    try:
        yield _locked_within(fd, timeout, UV_LOCK_CONTENTION_ERRNOS)
    finally:
        os.close(fd)


def _target_once_uv_is_idle(
    prefix: Path,
    installed: Callable[[], str | None],
    latest: str | None,
    tool_lock: Callable[[Path], AbstractContextManager[bool]],
) -> str | None:
    """Reads the installed version only once no uv run holds the tool folder, since an exact upgrade after a
    `lite update` or `uv tool upgrade` that went past the pick would move the install back down"""
    with tool_lock(prefix) as idle:
        return _upgrade_target(installed(), latest) if idle else None


def background_update(
    *,
    state_path: Path,
    prefix: Path,
    auto_update: bool,
    proxy_running: Callable[[], bool],
    environ: Mapping[str, str] = os.environ,
    installed: Callable[[], str | None] = installed_version,
    fetch_latest: Callable[[datetime], str | None] = _fetch_newest_release_uploaded_before,
    run: Callable[[tuple[str, ...], Mapping[str, str], Path, float | None], int] = run_quietly,
    which: Callable[[str], str | None] = shutil.which,
    compile_timeout: float = COMPILE_TIMEOUT_SECONDS,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    tool_lock: Callable[[Path], AbstractContextManager[bool]] = uv_tool_lock,
) -> None:
    """Record the newest release that has been on PyPI for `MIN_RELEASE_AGE`, then upgrade an unpinned uv tool
    install to exactly that release when it is newer and no `lite autoroute` proxy runs from its files, so a release
    pulled within its first days, as a compromised one is, never reaches the install by itself. When pypi.org cannot
    be reached nothing is upgraded, since no release's age is known. uv runs without a time limit, since stopping it
    while it swaps files leaves an install with no `lite` that uv itself cannot repair"""
    latest: Final = fetch_latest(now() - MIN_RELEASE_AGE)
    if latest is not None:
        write_state(state_path, read_state(state_path).model_copy(update={"latest_version": latest}))
    command: Final = upgrade_command(prefix, which) if auto_update else None
    if command is None or _upgrade_target(installed(), latest) is None:
        return
    state_dir: Final = state_path.parent
    with upgrade_lock(state_dir):
        if proxy_running() or folder_the_user_cannot_change(prefix) is not None:
            return
        target: Final = _target_once_uv_is_idle(prefix, installed, latest, tool_lock)
        if target is None:
            return
        if run(upgrading_to(command, target), package_manager_env(environ, prefix), state_dir, None) != 0:
            return
        compile_files: Final = compile_command(prefix, environ)
        if compile_files is not None:
            ensure_private_dir(state_dir)
            run(compile_files, _without_proxy_credentials(environ), state_dir, compile_timeout)


def _compile_past_a_closed_terminal(compile_files: tuple[str, ...], cwd: Path) -> None:
    """Ignores the hangup of a terminal that closes during the bytecode step, so lite finishes the step under the
    upgrade lock instead of leaving it running unlocked or the install partly compiled"""
    hangup: Final = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        run_quietly(compile_files, _without_proxy_credentials(os.environ), cwd=cwd, timeout=COMPILE_TIMEOUT_SECONDS)
    finally:
        signal.signal(signal.SIGHUP, signal.SIG_DFL if hangup is None else hangup)


@click.command()
def update() -> None:
    """Upgrade lite to the latest release"""
    prefix: Final = Path(sys.prefix)
    command: Final = upgrade_command(prefix)
    if command is None:
        raise click.ClickException(manual_upgrade_help(prefix))
    state_dir: Final = lite_state_dir()
    if root_runs_another_users_lite(prefix, state_dir, effective_uid()):
        raise click.ClickException(ROOT_UPGRADE_REFUSAL)
    unchangeable: Final = folder_the_user_cannot_change(prefix)
    if unchangeable is not None:
        raise click.ClickException(unchangeable_install_help(prefix, unchangeable))
    lock: Final = upgrade_lock(state_dir)
    acquire_upgrade_lock(lock, "Waiting for a lite upgrade that is already running to finish")
    try:
        returncode: Final = subprocess.run(command, env=package_manager_env(os.environ, prefix), check=False).returncode
        compile_files: Final = compile_command(prefix, os.environ) if returncode == 0 else None
        if compile_files is not None:
            ensure_private_dir(state_dir)
            _compile_past_a_closed_terminal(compile_files, state_dir)
    finally:
        lock.release()
    sys.exit(returncode)


def _is_terminal(stream: TextIO | None) -> bool:
    return stream is not None and stream.isatty()


def launch_hook(invoked_subcommand: str | None, after_command: Callable[[Callable[[], None]], object]) -> None:
    prefix: Final = Path(sys.prefix)
    notify_and_schedule_update(
        invoked_subcommand,
        after_command=after_command,
        interactive=_is_terminal(sys.stdin) and _is_terminal(sys.stderr),
        environ=os.environ,
        now=time.time(),
        state_path=update_state_path(prefix),
        prefix=prefix,
        root_for_another_user=root_runs_another_users_lite(prefix, lite_state_dir(), effective_uid()),
    )


def key_helper_hook() -> None:
    prefix: Final = Path(sys.prefix)
    schedule_update_check(
        environ=os.environ,
        now=time.time(),
        state_path=update_state_path(prefix),
        prefix=prefix,
        root_for_another_user=root_runs_another_users_lite(prefix, lite_state_dir(), effective_uid()),
    )


if __name__ == "__main__":
    from litellm_cli.main import (
        trust_system_certificates,  # pyright: ignore[reportUnknownVariableType]  # install-time alias of litellm/cli
    )

    from litellm.proxy.client.cli.commands.autoroute.process import recorded_proxy_is_running
    from litellm.proxy.client.cli.commands.local_proxy import local_proxy_is_running

    trust_system_certificates()
    background_update(
        state_path=update_state_path(Path(sys.prefix)),
        prefix=Path(sys.prefix),
        auto_update=auto_update_enabled(),
        proxy_running=lambda: recorded_proxy_is_running() or local_proxy_is_running(),
    )
