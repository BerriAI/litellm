import atexit
import secrets
import signal
import threading
from collections.abc import Callable, Mapping
from types import FrameType
from typing import Final

import click
import yaml
from filelock import BaseFileLock, Timeout
from pydantic import JsonValue, TypeAdapter, ValidationError

from ..claude_settings import (
    AUTOROUTE_BACKUP_PATH,
    CLAUDE_SETTINGS_PATH,
    ClaudeSettingsError,
    StaticToken,
    install_statusline_script,
    load_json_or_empty,
    merge_claude_settings,
    write_claude_settings,
)
from ..up import BackupRecord as ClaudeBackupRecord
from ..up import restore_claude_settings, write_backup
from ..update import lite_state_dir, unusable_upgrade_lock_help, upgrade_lock
from .config import AUTOROUTER_MODEL_NAME, master_key_from_config
from .process import (
    CONFIG_PATH,
    DEFAULT_AUTOROUTE_PORT,
    LOG_PATH,
    PidRecord,
    ProcessLaunchError,
    clear_pid_record,
    is_port_available,
    is_running,
    launch_proxy,
    missing_proxy_runtime_modules,
    poll_liveliness,
    read_pid_record,
    secure_create,
    stream_log,
    terminate,
    write_pid_record,
)
from .wizard import run_configure_wizard

_GENERATED_CONFIG_ADAPTER: Final = TypeAdapter(dict[str, JsonValue])
_STOP_SIGNALS: Final = (signal.SIGINT, signal.SIGTERM)
_TERMINAL_STOP_SIGNALS: Final = tuple(getattr(signal, name) for name in ("SIGHUP", "SIGQUIT") if hasattr(signal, name))


def _on_stop_signals(handler: Callable[[int, FrameType | None], None]) -> None:
    """Hangup and quit stay ignored when the caller ignores them, as a start under nohup does."""
    for stop_signal in _STOP_SIGNALS:
        signal.signal(stop_signal, handler)
    for stop_signal in _TERMINAL_STOP_SIGNALS:
        if signal.getsignal(stop_signal) is not signal.SIG_IGN:
            signal.signal(stop_signal, handler)


def _restore_claude_settings_or_report() -> bool:
    try:
        restore_claude_settings(CLAUDE_SETTINGS_PATH, AUTOROUTE_BACKUP_PATH)
    except ClaudeSettingsError as e:
        # Runs from atexit/a signal handler too, outside Click's own exception
        # handling -- raising here would only produce an unhandled-exception
        # warning on stderr, not a clean message.
        click.echo(str(e), err=True)
        return False
    return True


def _interrupt_startup(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def _wait_out_upgrade() -> BaseFileLock:
    """Keep the proxy from booting while an upgrade replaces the files it imports, and the next upgrade from
    starting before the proxy is recorded as running"""
    lock: Final = upgrade_lock(lite_state_dir())
    try:
        _acquire_announcing_any_wait(lock)
    except Timeout:
        raise click.ClickException("A lite upgrade is still running, try again in a few minutes")
    except OSError as e:
        raise click.ClickException(unusable_upgrade_lock_help(lock, e))
    return lock


def _acquire_announcing_any_wait(lock: BaseFileLock) -> None:
    try:
        lock.acquire(timeout=0)
    except Timeout:
        click.echo("Waiting for a lite upgrade to finish before starting the proxy", err=True)
        lock.acquire()


def _refuse_when_already_started(port: int) -> None:
    try:
        existing_pid: Final = read_pid_record()
    except ClaudeSettingsError as e:
        raise click.ClickException(str(e))
    if existing_pid is not None and is_running(existing_pid.pid, existing_pid.port):
        raise click.ClickException(
            "An ephemeral proxy is already running (lite autoroute start looks already active). "
            "Run `lite autoroute stop` first."
        )

    if AUTOROUTE_BACKUP_PATH.exists():
        raise click.ClickException(
            f"{AUTOROUTE_BACKUP_PATH} already exists -- `lite autoroute start` looks like it's already "
            "running (or crashed without cleanup). Run `lite autoroute stop` first."
        )

    if port == 4000:
        raise click.ClickException(
            "Port 4000 is the litellm proxy's own default and its launcher silently rebinds it to a random "
            "port when busy; pick a different --port."
        )

    if not is_port_available(port):
        raise click.ClickException(
            f"Port {port} on 127.0.0.1 is already in use. If a previous `lite autoroute start` is still "
            "running or crashed, run `lite autoroute stop`; otherwise pick a different port with --port."
        )


def _ensure_master_key() -> str:
    """Reuse the master key already persisted in the generated config.yaml, minting one only when absent.

    The generated config is the single home of the key: the proxy server authenticates against
    general_settings.master_key only (a key under litellm_settings is silently ignored, which
    would leave the ephemeral proxy with no real auth), and the file is written 0600 via
    secure_create. Reusing that persisted value keeps the key stable across `start` runs, so a
    client configured against one session keeps working in the next.
    """
    with open(CONFIG_PATH, "r") as f:
        try:
            generated: Final = _GENERATED_CONFIG_ADAPTER.validate_python(yaml.safe_load(f))
        except (yaml.YAMLError, ValidationError):
            raise click.ClickException(
                f"{CONFIG_PATH} is empty or corrupt. Run `lite autoroute configure` again to regenerate it."
            )
    persisted: Final = master_key_from_config(generated)
    if persisted is not None:
        return persisted
    master_key: Final = secrets.token_urlsafe(32)
    general_settings: Final = generated.get("general_settings")
    updated_settings: Final[dict[str, JsonValue]] = {
        **(general_settings if isinstance(general_settings, Mapping) else {}),
        "master_key": master_key,
    }
    updated: Final[dict[str, JsonValue]] = {**generated, "general_settings": updated_settings}
    with secure_create(CONFIG_PATH) as f:
        yaml.safe_dump(updated, f, sort_keys=False)
    return master_key


@click.group(name="autoroute")
def autoroute_group() -> None:
    """QA complexity-based auto-routing against models your key can already use"""


@autoroute_group.command("configure")
@click.pass_context
def configure(ctx: click.Context) -> None:
    """Discover accessible models and generate an ephemeral auto-router config"""
    run_configure_wizard(ctx)


_PORT_OPTION: Final = click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=DEFAULT_AUTOROUTE_PORT,
    show_default=True,
    help="Loopback port for the ephemeral proxy; stable across runs so configured clients keep working.",
)


@autoroute_group.command("start")
@_PORT_OPTION
def start(port: int) -> None:
    """Launch the ephemeral auto-router proxy and route Claude Code through it"""
    if not CONFIG_PATH.exists():
        raise click.ClickException("No config found. Run `lite autoroute configure` first.")

    missing: Final = missing_proxy_runtime_modules()
    if missing:
        raise click.ClickException(
            "lite autoroute start launches a local litellm proxy, which needs the proxy runtime that the "
            f"thin `litellm[cli]` install does not include (missing: {', '.join(missing)}). Install the "
            "proxy runtime with `uv tool install --force 'litellm[proxy]'`, or to QA a branch, "
            "`curl -fsSL https://raw.githubusercontent.com/BerriAI/litellm/<branch>/litellm/scripts/install.sh | "
            "LITELLM_CLI_REF=<branch> sh`."
        )

    _refuse_when_already_started(port)
    master_key: Final = _ensure_master_key()
    base_url: Final = f"http://127.0.0.1:{port}"
    stop_event: Final = threading.Event()

    def _handle_signal(_signum: int, _frame: FrameType | None) -> None:
        stop_event.set()

    upgrades_held_off: Final = _wait_out_upgrade()
    try:
        _refuse_when_already_started(port)
    except click.ClickException:
        upgrades_held_off.release()
        raise
    _on_stop_signals(_interrupt_startup)
    process: Final = launch_proxy(CONFIG_PATH, port, LOG_PATH)

    try:
        write_pid_record(PidRecord(pid=process.pid, port=port, config_path=str(CONFIG_PATH), log_path=str(LOG_PATH)))
        poll_liveliness(base_url, LOG_PATH, process)
        status_line: Final = install_statusline_script()
        original_existed: Final = CLAUDE_SETTINGS_PATH.exists()
        original_settings: Final = load_json_or_empty(CLAUDE_SETTINGS_PATH)
        write_backup(
            ClaudeBackupRecord(existed=original_existed, content=original_settings if original_existed else None),
            AUTOROUTE_BACKUP_PATH,
        )
        merged: Final = merge_claude_settings(
            original_settings,
            base_url,
            StaticToken(master_key),
            AUTOROUTER_MODEL_NAME,
            AUTOROUTER_MODEL_NAME,
            status_line=status_line,
        )
        CLAUDE_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_claude_settings(CLAUDE_SETTINGS_PATH, merged)
        _on_stop_signals(_handle_signal)
    except (ProcessLaunchError, ClaudeSettingsError) as e:
        terminate(process.pid, port)
        clear_pid_record()
        raise click.ClickException(str(e))
    except KeyboardInterrupt:
        _on_stop_signals(_handle_signal)
        terminate(process.pid, port)
        clear_pid_record()
        _restore_claude_settings_or_report()
        raise
    finally:
        upgrades_held_off.release()

    click.echo(f"litellm: ephemeral auto-router proxy up at {base_url} (pid {process.pid})")
    click.echo("Claude Code sessions started now will route through it. Press Ctrl-C to stop and restore.")

    restored: Final = threading.Lock()

    def _teardown() -> None:
        if not restored.acquire(blocking=False):
            return
        terminate(process.pid, port)
        clear_pid_record()
        if not _restore_claude_settings_or_report():
            return
        click.echo("\nStopped ephemeral proxy and restored Claude Code settings.")
        click.echo(
            f"Restart any Claude Code session still open from this session, or another local account could "
            f"bind the now-free port {port} and receive its requests. Do not use `lite autoroute start` on a "
            f"shared or multi-tenant host."
        )

    atexit.register(_teardown)

    log_thread: Final = threading.Thread(target=stream_log, args=(LOG_PATH, stop_event), daemon=True)
    log_thread.start()

    stop_event.wait()
    _teardown()


@autoroute_group.command("stop")
def stop() -> None:
    """Restore Claude Code settings and stop a leftover ephemeral proxy, if any"""
    try:
        record: PidRecord | None = read_pid_record()
    except ClaudeSettingsError as e:
        # stop is the crash-recovery path -- a corrupt pid record must not block it; clear the
        # unusable record and keep going rather than leaving the user with no way to clean up.
        click.echo(f"{e} Clearing it and continuing cleanup.", err=True)
        record = None
    if record is not None and is_running(record.pid, record.port):
        terminate(record.pid, record.port)
        click.echo(f"Stopped leftover ephemeral proxy (pid {record.pid}).")
    clear_pid_record()

    try:
        restored: Final = restore_claude_settings(CLAUDE_SETTINGS_PATH, AUTOROUTE_BACKUP_PATH)
    except ClaudeSettingsError as e:
        raise click.ClickException(str(e))
    if restored is None:
        click.echo("Nothing to restore.")
    elif restored.existed:
        click.echo(f"Restored {CLAUDE_SETTINGS_PATH} to its original contents.")
    else:
        click.echo(f"Removed {CLAUDE_SETTINGS_PATH} (it did not exist before `lite autoroute start`).")


AUTOROUTE_ALIAS_DEPRECATION_NOTICE: Final = (
    "`lite autoroute {retired}` is deprecated and will be removed in a future release; "
    "run `lite autoroute {current}` instead, it takes the same options."
)


def _warn_deprecated_alias(retired: str, current: str) -> None:
    click.secho(AUTOROUTE_ALIAS_DEPRECATION_NOTICE.format(retired=retired, current=current), err=True, fg="yellow")


@autoroute_group.command("up", hidden=True)
@_PORT_OPTION
@click.pass_context
def up(ctx: click.Context, port: int) -> None:
    """Deprecated alias of `lite autoroute start`"""
    _warn_deprecated_alias("up", "start")
    ctx.invoke(start, port=port)


@autoroute_group.command("down", hidden=True)
@click.pass_context
def down(ctx: click.Context) -> None:
    """Deprecated alias of `lite autoroute stop`"""
    _warn_deprecated_alias("down", "stop")
    ctx.invoke(stop)


__all__ = ["autoroute_group"]
