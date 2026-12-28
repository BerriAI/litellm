import atexit
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import IO, Final

import click
from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.cli_keyring import SecretVault
from litellm.litellm_core_utils.cli_token_utils import is_cli_token_fresh
from litellm.litellm_core_utils.private_json import ensure_private_dir

from .agents import AgentRunError, resolve_api_key, verify_proxy_key
from .auth import (
    CliContextObj,
    cli_context_obj,
    context_secret_vault,
    get_stored_api_key,
    is_pkce_login,
    load_token,
    login,
    login_pkce_from_env,
    login_team_from_env,
)
from .claude_settings import (
    BACKUP_PATH,
    CLAUDE_SETTINGS_PATH,
    ClaudeSettingsError,
    StaticToken,
    install_statusline_script,
    load_json_or_empty,
    merge_claude_settings,
    write_claude_settings,
)
from .config import pkce_default


class UpError(ClaudeSettingsError):
    """Raised for any user-actionable failure while starting/stopping interception."""


@dataclass(frozen=True, slots=True)
class BackupRecord:
    """Snapshot of ~/.claude/settings.json taken right before `lite up` patches it."""

    existed: bool
    content: dict[str, JsonValue] | None


_BACKUP_RECORD_ADAPTER: Final = TypeAdapter(BackupRecord)


@contextlib.contextmanager
def secure_create(path: Path) -> Iterator[IO[str]]:
    """Open path for writing with mode 0600 fixed up before any content is written.

    A plain `open(path, "w")` creates a *new* file at the umask-derived default (commonly 0644)
    and leaves it world- or group-readable until a later `chmod` call catches up -- a real window
    in which a file holding a credential is readable by another local account. Passing the mode to
    `os.open` closes that window for a brand-new file, but `O_CREAT`'s mode argument is only
    applied on creation: if the file already exists its old, broader permissions carry over
    untouched. `os.fchmod` right after opening -- before a single byte of the new content is
    written -- covers both cases.
    """
    fd: Final = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    f: Final[IO[str]] = os.fdopen(fd, "w")
    try:
        yield f
    finally:
        f.close()


def write_backup(record: BackupRecord, backup_path: Path | None = None) -> None:
    path: Final = backup_path if backup_path is not None else BACKUP_PATH
    ensure_private_dir(path.parent)
    with secure_create(path) as f:
        json.dump({"existed": record.existed, "content": record.content}, f, indent=2)


def read_backup(backup_path: Path | None = None) -> BackupRecord | None:
    path: Final = backup_path if backup_path is not None else BACKUP_PATH
    if not path.exists():
        return None
    with open(path, "r") as f:
        content: Final = f.read()
    try:
        return _BACKUP_RECORD_ADAPTER.validate_json(content)
    except ValidationError:
        raise UpError(f"{path} contains invalid or unexpected JSON; cannot restore from it safely.")


def restore_claude_settings(settings_path: Path | None = None, backup_path: Path | None = None) -> BackupRecord | None:
    """Restore settings_path from the backup at backup_path, then delete the backup.

    Returns the restored record, or None if there was nothing to restore.
    """
    resolved_settings_path: Final = settings_path if settings_path is not None else CLAUDE_SETTINGS_PATH
    resolved_backup_path: Final = backup_path if backup_path is not None else BACKUP_PATH
    record: Final = read_backup(resolved_backup_path)
    if record is None:
        return None
    if record.existed and record.content is not None:
        resolved_settings_path.parent.mkdir(parents=True, exist_ok=True)
        write_claude_settings(resolved_settings_path, record.content)
    elif resolved_settings_path.exists():
        resolved_settings_path.unlink()
    resolved_backup_path.unlink()
    return record


def _usable_login(api_key: str | None, vault: SecretVault) -> bool:
    if api_key is None:
        return False
    token_data: Final = load_token(vault=vault)
    return token_data is not None and is_cli_token_fresh(token_data)


def _key_resolved_on_the_way_in(ctx_obj: CliContextObj, base_url: str, vault: SecretVault) -> str | None:
    if ctx_obj.get("api_key_from_token_file"):
        return ctx_obj.get("api_key")
    return get_stored_api_key(expected_base_url=base_url, vault=vault)


def ensure_fresh_login(ctx: click.Context) -> None:
    ctx_obj: Final = cli_context_obj(ctx)
    base_url: Final = ctx_obj["base_url"].rstrip("/")
    vault: Final = context_secret_vault(ctx)
    if _usable_login(_key_resolved_on_the_way_in(ctx_obj, base_url, vault), vault):
        return

    pkce: Final = login_pkce_from_env(default=is_pkce_login(load_token(vault=vault), base_url) or pkce_default())
    login_command: Final = "lite login --pkce" if pkce else "lite login"
    if not sys.stdin.isatty():
        raise UpError(f"No fresh LiteLLM login found for this proxy. Run `{login_command}` first.")

    click.echo("No fresh LiteLLM login found for this proxy; starting login...")
    ctx.invoke(login, config_claude=False, pkce=pkce, team=login_team_from_env())
    if not _usable_login(get_stored_api_key(expected_base_url=base_url, vault=vault), vault):
        raise UpError("Login did not produce a usable token.")


def _restore_and_report() -> None:
    record: Final = restore_claude_settings()
    if record is None:
        click.echo("Nothing to restore.")
        return
    if record.existed:
        click.echo(f"Restored {CLAUDE_SETTINGS_PATH} to its original contents.")
    else:
        click.echo(f"Removed {CLAUDE_SETTINGS_PATH} (it did not exist before `lite up`).")


_CLAUDE_PINNED_MODEL_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
    }
)


def _strip_claude_model_pins(settings: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    raw_env: Final = settings.get("env")
    stripped_env: Final[Mapping[str, JsonValue] | None] = (
        {key: value for key, value in raw_env.items() if key not in _CLAUDE_PINNED_MODEL_ENV_KEYS}
        if isinstance(raw_env, Mapping)
        else None
    )
    return {
        key: (stripped_env if key == "env" and stripped_env is not None else value)
        for key, value in settings.items()
        if key != "model"
    }


def _pick_up_local_model(base_url: str, api_key: str) -> str | None:
    from .local_proxy import pick_local_model

    return pick_local_model(base_url, api_key=api_key, binary="claude")


def _resolve_up_target(
    ctx: click.Context,
    *,
    local: bool,
    local_port: int,
) -> tuple[str, str, subprocess.Popen[bytes] | None]:
    if local:
        from .local_proxy import LocalProxyError, ensure_local_proxy, explicit_cli_api_key

        explicit_key: Final = explicit_cli_api_key(ctx)
        try:
            resolved_url, resolved_key, local_proc = ensure_local_proxy(
                port=local_port,
                explicit_api_key=explicit_key,
            )
        except LocalProxyError as e:
            raise click.ClickException(str(e)) from None
        return resolved_url, resolved_key, local_proc

    ctx_obj: Final = cli_context_obj(ctx)
    remote_url: Final = ctx_obj["base_url"]
    try:
        ensure_fresh_login(ctx)
        remote_key: Final = resolve_api_key(ctx)
        verify_proxy_key(remote_url, remote_key)
    except (AgentRunError, ClaudeSettingsError) as e:
        raise click.ClickException(str(e))
    return remote_url, remote_key, None


@click.command(name="up")
@click.option(
    "--local",
    is_flag=True,
    default=False,
    help="Connect to a zero-config local LiteLLM proxy on 127.0.0.1 (auto-starts one if `litellm[proxy]` is installed).",
)
@click.option("--local-port", default=4000, type=int, help="Port for the --local LiteLLM proxy (default: 4000).")
@click.option(
    "--model",
    "model",
    default=None,
    help="Model to pin in Claude Code settings while `lite up --local` is active.",
)
@click.pass_context
def up(ctx: click.Context, local: bool, local_port: int, model: str | None) -> None:
    """Route every Claude Code session through your LiteLLM proxy until stopped.

    Patches ~/.claude/settings.json so Claude Code picks up the proxy on its own
    next startup, from any terminal -- no need to launch it through `lite`. The
    key written is the one this command resolved (your fresh `lite login`, or an
    explicit --api-key), copied in as a static token for as long as `up` runs.
    Press Ctrl-C to stop and restore your original settings. Assumes the proxy
    is already running unless --local is passed. Cursor is not supported: it has
    no equivalent file-based config to patch.
    """
    base_url, api_key, spawned_proxy = _resolve_up_target(ctx, local=local, local_port=local_port)
    chosen_model: Final[str | None] = (
        (model.strip() if model and model.strip() else _pick_up_local_model(base_url, api_key))
        if local
        else (model.strip() if model and model.strip() else None)
    )

    try:
        if BACKUP_PATH.exists():
            raise UpError(
                f"{BACKUP_PATH} already exists -- `lite up` looks like it's already "
                "running (or crashed without cleanup). Run `lite down` first."
            )

        status_line: Final = install_statusline_script()
        original_existed: Final = CLAUDE_SETTINGS_PATH.exists()
        original_settings: Final = load_json_or_empty(CLAUDE_SETTINGS_PATH)
        write_backup(
            BackupRecord(
                existed=original_existed,
                content=original_settings if original_existed else None,
            )
        )

        CLAUDE_SETTINGS_PATH.parent.mkdir(exist_ok=True)
        base_settings: Final = (
            _strip_claude_model_pins(original_settings) if local and chosen_model is None else original_settings
        )
        merged: Final = merge_claude_settings(
            base_settings,
            base_url,
            StaticToken(api_key),
            default_model=chosen_model,
            tier_model=chosen_model,
            status_line=status_line,
        )
        write_claude_settings(CLAUDE_SETTINGS_PATH, merged)
    except (AgentRunError, ClaudeSettingsError) as e:
        if spawned_proxy is not None:
            from .local_proxy import stop_local_proxy as _stop_proxy

            _stop_proxy(spawned_proxy)
        raise click.ClickException(str(e))

    click.echo(f"litellm: routing Claude Code through proxy at {base_url.rstrip('/')}")
    click.echo("Press Ctrl-C to stop and restore your original settings.")

    stop_event: Final = threading.Event()
    restored: Final = threading.Lock()

    def _handle_signal(_signum: int, _frame: FrameType | None) -> None:
        stop_event.set()

    def _restore_once() -> None:
        if not restored.acquire(blocking=False):
            return
        try:
            _restore_and_report()
        except ClaudeSettingsError as e:
            # Runs from atexit/a signal handler, outside Click's own exception
            # handling -- raising here would only produce an unhandled-exception
            # warning on stderr, not a clean message.
            click.echo(str(e), err=True)
        finally:
            if spawned_proxy is not None:
                from .local_proxy import stop_local_proxy as _stop_local

                _stop_local(spawned_proxy)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    sighup: Final = getattr(signal, "SIGHUP", None)
    if sighup is not None:
        signal.signal(sighup, _handle_signal)
    atexit.register(_restore_once)

    stop_event.wait()
    _restore_once()


@click.command(name="down")
def down() -> None:
    """Restore ~/.claude/settings.json if a `lite up` session left it patched.

    Use this after a `lite up` process was killed uncleanly (e.g. `kill -9`)
    instead of stopped with Ctrl-C.
    """
    try:
        _restore_and_report()
    except ClaudeSettingsError as e:
        raise click.ClickException(str(e))


__all__ = [
    "BACKUP_PATH",
    "CLAUDE_SETTINGS_PATH",
    "BackupRecord",
    "ClaudeSettingsError",
    "UpError",
    "down",
    "load_json_or_empty",
    "merge_claude_settings",
    "read_backup",
    "restore_claude_settings",
    "up",
    "write_backup",
]
