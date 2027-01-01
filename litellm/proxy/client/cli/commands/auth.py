import json
import os
import sys
import time
import webbrowser
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Final, NoReturn, Protocol, TypeVar
from urllib.parse import urlencode

import click
import requests
from filelock import Timeout
from pydantic import ConfigDict, TypeAdapter
from rich.console import Console
from rich.table import Table
from typing_extensions import NotRequired, ReadOnly, TypedDict, assert_never

from litellm.litellm_core_utils.cli_keyring import (
    DISABLE_KEYRING_ENV_VAR,
    SYSTEM_KEYRING,
    KeyringDisabled,
    KeyringDiscardsWrites,
    KeyringNotInstalled,
    KeyringUnreachable,
    SecretErased,
    SecretFound,
    SecretMissing,
    SecretStored,
    SecretStranded,
    SecretVault,
)
from litellm.litellm_core_utils.cli_token_utils import (
    CliTokenRecord,
    CredentialNotCleared,
    CredentialNotLoaded,
    CredentialNotRecorded,
    CredentialNotSaved,
    LoginRecordNotMoved,
    SecretSave,
    clear_cli_token,
    cli_token_lock,
    get_cli_token_file_path,
    is_cli_token_fresh,
    load_cli_token,
    load_cli_token_left_in_keychain,
    probe_cli_token_store,
    read_cli_token,
    save_cli_token,
)
from litellm.litellm_core_utils.object_access import as_object_list, joined, length_of, require_get, subscript
from litellm.proxy.client.mcp_headers import MCP_API_KEY_HEADER, MCP_HEADERS_FLAG

from ..presentation import interactive_terminal
from .claude_settings import (
    STARTING_MODEL_ROLE,
    ApiKeyHelper,
    ClaudeCredential,
    ClaudeSettingsError,
    KeepModel,
    StaticToken,
    claude_settings_path,
    configure_claude_settings,
    configure_state_path,
    lite_api_key_helper,
    refuse_while_owned,
    remove_launch_settings_files,
    settings_file_owners,
)
from .config import pkce_default
from .pkce_login import (
    Http,
    PkceFailure,
    RevocationUnavailable,
    fresh_api_key,
    pkce_token_record,
    revoke_stored_credential,
    run_pkce_login,
    same_credential_scope,
)


class CliTokenData(TypedDict):
    base_url: str
    key: str
    user_id: str
    user_email: str
    user_role: str
    auth_header_name: str
    jwt_token: str
    timestamp: float
    expires_at: ReadOnly[NotRequired[float]]
    refresh_token: ReadOnly[NotRequired[str]]
    client_id: ReadOnly[NotRequired[str]]
    token_endpoint: ReadOnly[NotRequired[str]]
    revocation_endpoint: ReadOnly[NotRequired[str]]
    resource: ReadOnly[NotRequired[str]]
    team_id: ReadOnly[NotRequired[str | None]]


class CliTeam(TypedDict, total=False):
    team_id: str | None
    team_alias: str | None
    models: list[str]
    max_budget: float | None


class CliContextObj(TypedDict):
    base_url: str
    base_url_explicit: NotRequired[bool]
    secret_vault: NotRequired[ReadOnly[SecretVault]]
    api_key: ReadOnly[NotRequired[str | None]]
    api_key_from_token_file: ReadOnly[NotRequired[bool]]


class _CliContextObjView(Protocol):
    @property
    def obj(self) -> CliContextObj: ...


class _OptionalCliContextObjView(Protocol):
    @property
    def obj(self) -> CliContextObj | None: ...


def cli_context_obj(view: _CliContextObjView) -> CliContextObj:
    return view.obj


def _optional_cli_context_obj(view: _OptionalCliContextObjView) -> CliContextObj | None:
    return view.obj


class CliPollData(TypedDict, total=False):
    status: str
    key: str
    user_id: str
    teams: list[str]
    team_details: object
    requires_team_selection: bool
    team_id: str


class CliSsoStartData(TypedDict):
    login_id: ReadOnly[str]
    poll_secret: ReadOnly[str]
    user_code: ReadOnly[str]
    verification_uri_complete: ReadOnly[NotRequired[str]]


class CliAuthResult(TypedDict):
    api_key: str
    user_id: str | None
    teams: list[str]
    team_id: str | None


@dataclass(frozen=True, slots=True)
class CliLoginFailure:
    reason: str


LOGIN_TIMED_OUT: Final = CliLoginFailure(
    "Authentication timed out. The proxy never reported the browser sign-in as finished. "
    "Run `lite login` again and finish the sign-in in the browser within 5 minutes. "
    "If the page or the lines above showed an error, check the proxy logs for details."
)

TEAM_NOT_PICKED: Final = CliLoginFailure(
    "No team was picked because the team prompt was cancelled or got no input, so the proxy issued no key. "
    "Run `lite login` again and enter a team's "
    "index number or 'skip' at the team prompt."
)


_TeamMapping = TypeVar("_TeamMapping", bound=Mapping[str, object])

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)

_PROXY_KEY_CHECK_TIMEOUT_SECONDS: Final = 3
_PROXY_REJECTED_KEY_STATUSES: Final = frozenset({401, 403})

KEYRING_INSTALL_HINT: Final = "pip install 'litellm[cli]'"

KEYRING_ENABLE_HINT: Final = "keyring --enable (or unset PYTHON_KEYRING_BACKEND)"

STRANDED_CREDENTIAL_MESSAGE: Final = (
    "Logged out locally, but your credential is still in the OS keychain and could not be removed."
)

UNCHECKED_KEYCHAIN_MESSAGE: Final = (
    "Logged out locally, but your OS keychain could not be checked, so a credential stored there by "
    "an earlier login may still be usable."
)


def storage_notice(outcome: SecretSave) -> str:
    """Tell the user where the credential ended up, and how to get keychain storage if it did not."""
    path: Final = get_cli_token_file_path()
    match outcome:
        case SecretStored():
            return "Credential stored in your OS keychain."
        case KeyringNotInstalled():
            return (
                f"Credential stored in {path} (owner-only). "
                f"For OS keychain storage, install the keyring package with: {KEYRING_INSTALL_HINT}"
            )
        case KeyringDisabled():
            return f"Keychain storage is off ({DISABLE_KEYRING_ENV_VAR}). Credential stored in {path} (owner-only)."
        case KeyringUnreachable():
            return f"No OS keychain available. Credential stored in {path} (owner-only)."
        case KeyringDiscardsWrites():
            return (
                f"Your keyring backend keeps nothing it is given, so the credential was stored in {path} "
                f"(owner-only) instead. For OS keychain storage, run: {KEYRING_ENABLE_HINT}"
            )
        case CredentialNotSaved(detail=detail):
            return (
                f"Signed in, but the credential could not be saved to {path}: {detail}. "
                "Any login you already had is untouched. Run 'lite login' again once that path is "
                "writable, or 'lite logout' to clear whatever is stored now."
            )
        case CredentialNotRecorded():
            return (
                f"Signed in, and the credential is in your OS keychain, but {path} could not be "
                "replaced, so it still describes your previous login and may still hold its "
                "credential. Run 'lite login' again once that path is writable, or 'lite logout' "
                "to clear both."
            )


def keychain_unreadable_notice(vault: SecretVault, login_command: str = "lite login") -> str:
    """Explain why the secret half of a stored login cannot be produced, and what fixes it"""
    match vault.read():
        case KeyringNotInstalled():
            return (
                "Your credential is in your OS keychain, which this install cannot read without the "
                f"keyring package. Install it with: {KEYRING_INSTALL_HINT}, or run '{login_command}' to start over."
            )
        case KeyringDisabled():
            return (
                f"Your credential is in your OS keychain, which {DISABLE_KEYRING_ENV_VAR} is blocking. "
                f"Unset it, or run '{login_command}' to start over."
            )
        case KeyringUnreachable():
            return (
                "Your credential is in your OS keychain, which could not be read. Unlock it, or run "
                f"'{login_command}' to start over."
            )
        case SecretFound() | SecretMissing():
            return f"Your credential could not be read from your OS keychain. Run '{login_command}' to start over."


def context_secret_vault(ctx: click.Context) -> SecretVault:
    """Where this invocation reads and writes secret material; injectable through ctx.obj for tests"""
    ctx_obj: Final = _optional_cli_context_obj(ctx)
    if ctx_obj is None:
        return SYSTEM_KEYRING
    return ctx_obj.get("secret_vault") or SYSTEM_KEYRING


def load_token(*, vault: SecretVault = SYSTEM_KEYRING) -> Mapping[str, object] | None:
    """Read a stored credential, reporting lock failures separately from a missing login."""
    match read_cli_token(vault=vault):
        case CliTokenRecord() as record:
            return record.model_dump(exclude_none=True)
        case CredentialNotLoaded(detail=detail):
            _raise_credential_error(detail)
        case None:
            return None


def is_pkce_login(token_data: Mapping[str, object] | None, base_url: str) -> bool:
    return (
        token_data is not None
        and token_data.get("refresh_token") is not None
        and token_data.get("base_url") == base_url.rstrip("/")
    )


def _login_left_in_keychain(vault: SecretVault) -> Mapping[str, object] | None:
    """The login an earlier logout left in a keychain it could not reach"""
    left: Final = load_cli_token_left_in_keychain(vault=vault)
    return None if left is None else left.model_dump(exclude_none=True)


def _same_refresh_token(left: Mapping[str, object] | None, current: Mapping[str, object] | None) -> bool:
    return left is not None and current is not None and left.get("refresh_token") == current.get("refresh_token")


def _credentials_to_revoke(vault: SecretVault) -> tuple[Mapping[str, object], ...]:
    left: Final = _login_left_in_keychain(vault)
    current: Final = load_token(vault=vault)
    if current is None or _same_refresh_token(left, current):
        return () if left is None else (left,)
    return (current,) if left is None else (left, current)


def save_token(record: CliTokenData, *, vault: SecretVault = SYSTEM_KEYRING) -> SecretSave:
    """Store a credential the PKCE layer produced, secret in the vault and the rest on disk"""
    return save_cli_token(CliTokenRecord(**record), vault=vault)


def _renewal_saver(vault: SecretVault, http: Http) -> Callable[[CliTokenData], None]:
    """Persist a silently renewed credential, and say on stderr when no store would keep it.

    A renewal rotates the refresh token, so a rotation that is never stored logs this
    machine out on the next command; the user hears about it rather than guessing. The save
    can take the keychain entry of a login an earlier logout could not end, which leaves no
    other record of that login's refresh token, so it is revoked the way a login revokes it.
    """

    def save(record: CliTokenData) -> None:
        left: Final = _login_left_in_keychain(vault)
        outcome: Final = save_token(record, vault=vault)
        if isinstance(outcome, (CredentialNotSaved, CredentialNotRecorded)):
            _warn(storage_notice(outcome))
        if left is not None:
            _revoke_the_replaced_login(left, http, _warn)

    return save


def _renewal_reader(vault: SecretVault) -> Callable[[], Mapping[str, object] | None]:
    """Re-read the record mid-renewal, so a rotation a sibling `lite` process saved is seen"""

    def reload() -> Mapping[str, object] | None:
        return load_token(vault=vault)

    return reload


def get_stored_api_key(
    expected_base_url: str | None = None,
    *,
    vault: SecretVault = SYSTEM_KEYRING,
) -> str | None:
    """Get the stored API key.

    If expected_base_url is provided, the key is only returned when it was
    originally issued for that URL. This prevents credential leakage when the
    CLI is pointed at a different (possibly malicious) server. A key obtained by
    ``lite login --pkce`` is refreshed here once it nears expiry.
    """
    token_data: Final = load_token(vault=vault)
    if token_data is None:
        return None
    if expected_base_url is not None and token_data.get("base_url") != expected_base_url.rstrip("/"):
        return None
    return _fresh_stored_key(token_data, vault)


def stored_pkce_key_provider(base_url: str, key: str, vault: SecretVault) -> Callable[[], str | None] | None:
    login: Final = load_token(vault=vault)
    if login is None or login.get("key") != key or not is_pkce_login(login, base_url):
        return None
    lock: Final = Lock()

    def current_key() -> str | None:
        with lock:
            current: Final = load_token(vault=vault)
            if current is None or not is_pkce_login(current, base_url) or not same_credential_scope(login, current):
                return None
            return _fresh_stored_key(current, vault)

    return current_key


def _fresh_stored_key(token_data: Mapping[str, object], vault: SecretVault) -> str | None:
    http: Final = requests.Session()
    return fresh_api_key(
        token_data,
        _renewal_saver(vault, http),
        http,
        reload=_renewal_reader(vault),
        probe_store=probe_cli_token_store,
        warn=_warn,
        lock_failure=_raise_credential_error,
    )


def _warn(message: str) -> None:
    click.echo(message, err=True)


def _raise_credential_error(message: str) -> NoReturn:
    raise click.ClickException(message)


def _login_command(renews: bool) -> str:
    return "lite login --pkce" if renews else "lite login"


def sized_len(value: object) -> int:
    return length_of(value)


def joined_names(names: object) -> str:
    return joined(", ", names)


def models_summary(models: object) -> str:
    if not models:
        return "All models"
    count: Final = length_of(models)
    if count > 3:
        return joined_names(subscript(models, slice(None, 3))) + f" (+{count - 3} more)"
    return joined_names(models)


# Team selection utilities
def display_teams_table(teams: list[CliTeam]) -> None:
    """Display teams in a formatted table"""
    console: Final = Console()

    if not teams:
        console.print("No teams found for your user.")
        return

    table: Final = Table(title="Available Teams")
    table.add_column("Index", style="cyan", no_wrap=True)
    table.add_column("Team Alias", style="magenta")
    table.add_column("Team ID", style="green")
    table.add_column("Models", style="yellow")
    table.add_column("Max Budget", style="blue")

    for i, team in enumerate(teams):
        team_alias = team.get("team_alias") or "N/A"
        team_id = team.get("team_id", "N/A")
        models = team.get("models", [])
        max_budget = team.get("max_budget")

        # Format models list
        if models:
            if len(models) > 3:
                models_str = ", ".join(models[:3]) + f" (+{len(models) - 3} more)"
            else:
                models_str = ", ".join(models)
        else:
            models_str = "All models"

        # Format budget
        budget_str = f"${max_budget}" if max_budget else "Unlimited"

        table.add_row(str(i + 1), team_alias, team_id, models_str, budget_str)

    console.print(table)


def get_key_input():
    """Get a single key input from the user (cross-platform)"""
    try:
        if sys.platform == "win32":
            import msvcrt

            key = msvcrt.getch()
            if key == b"\xe0":  # Arrow keys on Windows
                key = msvcrt.getch()
                if key == b"H":  # Up arrow
                    return "up"
                elif key == b"P":  # Down arrow
                    return "down"
            elif key == b"\r":  # Enter key
                return "enter"
            elif key == b"\x1b":  # Escape key
                return "escape"
            elif key == b"q":
                return "quit"
            return None
        else:
            import termios
            import tty

            fd: Final = sys.stdin.fileno()
            old_settings: Final = termios.tcgetattr(fd)
            try:
                tty.setraw(sys.stdin.fileno())
                key = sys.stdin.read(1)

                if key == "\x1b":  # Escape sequence
                    key += sys.stdin.read(2)
                    if key == "\x1b[A":  # Up arrow
                        return "up"
                    elif key == "\x1b[B":  # Down arrow
                        return "down"
                    elif key == "\x1b":  # Just escape
                        return "escape"
                elif key == "\r" or key == "\n":  # Enter key
                    return "enter"
                elif key == "q":
                    return "quit"
                return None
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except ImportError:
        # Fallback to simple input if termios/msvcrt not available
        return None


def display_interactive_team_selection(teams: Sequence[Mapping[str, object]], selected_index: int = 0) -> None:
    """Display teams with one highlighted for selection"""
    console: Final = Console()

    # Clear the screen using Rich's method
    console.clear()

    console.print("Select a Team (Use up/down arrows, Enter to select, 'q' to skip):\n")

    for i, team in enumerate(teams):
        team_alias = team.get("team_alias") or "N/A"
        team_id = team.get("team_id", "N/A")
        models = team.get("models", [])
        max_budget = team.get("max_budget")

        models_str = models_summary(models)

        # Format budget
        budget_str = f"${max_budget}" if max_budget else "Unlimited"

        # Highlight the selected item
        if i == selected_index:
            console.print(f"> [bold cyan]{team_alias}[/bold cyan] ({team_id})")
            console.print(f"   Models: [yellow]{models_str}[/yellow]")
            console.print(f"   Budget: [blue]{budget_str}[/blue]\n")
        else:
            console.print(f"  [dim]{team_alias}[/dim] ({team_id})")
            console.print(f"   Models: [dim]{models_str}[/dim]")
            console.print(f"   Budget: [dim]{budget_str}[/dim]\n")


def prompt_team_selection(teams: Sequence[_TeamMapping]) -> _TeamMapping | None:
    """Interactive team selection with arrow keys"""
    if not teams:
        return None

    selected_index = 0

    try:
        # Check if we can use interactive mode
        if not sys.stdin.isatty():
            # Fallback to simple selection for non-interactive environments
            return prompt_team_selection_fallback(teams)

        while True:
            display_interactive_team_selection(teams, selected_index)

            key = get_key_input()

            if key == "up":
                selected_index = (selected_index - 1) % len(teams)
            elif key == "down":
                selected_index = (selected_index + 1) % len(teams)
            elif key == "enter":
                selected_team = teams[selected_index]
                # Clear screen and show selection
                console = Console()
                console.clear()
                click.echo(f"Selected team: {selected_team.get('team_alias', 'N/A')} ({selected_team.get('team_id')})")
                return selected_team
            elif key == "quit" or key == "escape":
                # Clear screen
                console = Console()
                console.clear()
                click.echo("Team selection skipped.")
                return None
            elif key is None:
                # If we can't get key input, fall back to simple selection
                return prompt_team_selection_fallback(teams)

    except KeyboardInterrupt:
        console = Console()
        console.clear()
        click.echo("\nTeam selection cancelled.")
        return None
    except Exception:
        # If interactive mode fails, fall back to simple selection
        return prompt_team_selection_fallback(teams)


def prompt_team_selection_fallback(
    teams: Sequence[_TeamMapping],
) -> _TeamMapping | None:
    """Fallback team selection for non-interactive environments"""
    if not teams:
        return None

    while True:
        try:
            prompt_response: str = click.prompt(
                "\nSelect a team by entering the index number (or 'skip' to continue without a team)",
                type=str,
            )
            choice = prompt_response.strip()

            if choice.lower() == "skip":
                return None

            index = int(choice) - 1
            if 0 <= index < len(teams):
                selected_team = teams[index]
                click.echo(
                    f"\nSelected team: {selected_team.get('team_alias', 'N/A')} ({selected_team.get('team_id')})"
                )
                return selected_team
            else:
                click.echo(f"Invalid selection. Please enter a number between 1 and {len(teams)}")
        except ValueError:
            click.echo("Invalid input. Please enter a number or 'skip'")
        except KeyboardInterrupt:
            click.echo("\nTeam selection cancelled.")
            return None


def _response_error_detail(response: requests.Response) -> str | None:
    try:
        body: Final = _JSON_OBJECT.validate_python(response.json())
    except ValueError:
        return None
    detail: Final = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, str) and detail:
        return detail
    return None


def _polling_error_message(response: requests.Response) -> str:
    detail: Final = _response_error_detail(response)
    if detail:
        return f"Polling error: HTTP {response.status_code}: {detail}"
    return f"Polling error: HTTP {response.status_code}"


def _is_permanent_polling_error(status_code: int) -> bool:
    return 400 <= status_code < 500 and status_code != 429


# Polling-based authentication - no local server needed
def _poll_for_ready_data(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    total_timeout: int = 300,
    poll_interval: int = 2,
    request_timeout: int = 10,
    pending_message: str | None = None,
    pending_log_every: int = 10,
    other_status_message: str | None = None,
    other_status_log_every: int = 10,
    http_error_log_every: int = 10,
    connection_error_log_every: int = 10,
) -> CliPollData | None:
    for attempt in range(total_timeout // poll_interval):
        try:
            response = requests.get(url, headers=headers, timeout=request_timeout)
            if response.status_code == 200:
                data: CliPollData = response.json()
                status = data.get("status")
                if status == "ready":
                    return data
                if status == "pending":
                    if pending_message and pending_log_every > 0 and attempt % pending_log_every == 0:
                        click.echo(pending_message)
                elif other_status_message and other_status_log_every > 0 and attempt % other_status_log_every == 0:
                    click.echo(other_status_message)
            elif _is_permanent_polling_error(response.status_code):
                detail = _response_error_detail(response)
                raise ValueError(
                    f"The proxy rejected the login session with HTTP {response.status_code}"
                    + (f": {detail}" if detail else f" and no error detail (from {url})")
                )
            elif http_error_log_every > 0 and attempt % http_error_log_every == 0:
                click.echo(_polling_error_message(response))
        except requests.RequestException as e:
            if connection_error_log_every > 0 and attempt % connection_error_log_every == 0:
                click.echo(f"Connection error (will retry): {e}")
        time.sleep(poll_interval)
    return None


def _normalize_teams(teams: object, team_details: object) -> list[CliTeam]:
    """If team_details are a

    Args:
        teams (_type_): _description_
        team_details (_type_): _description_

    Returns:
        _type_: _description_
    """
    team_detail_list: Final = as_object_list(team_details)
    if team_detail_list:
        return [
            {
                "team_id": i.get("team_id") or i.get("id"),
                "team_alias": i.get("team_alias"),
            }
            for i in team_detail_list
            if isinstance(i, dict) and (i.get("team_id") or i.get("id"))
        ]
    team_list: Final = as_object_list(teams)
    if team_list is not None:
        return [{"team_id": str(t), "team_alias": None} for t in team_list]
    return []


def _start_cli_sso_flow(base_url: str) -> CliSsoStartData:
    start_url: Final = f"{base_url}/sso/cli/start"
    try:
        response: Final = requests.post(start_url, timeout=10)
    except requests.RequestException as e:
        raise ValueError(
            f"Could not reach the proxy at {start_url}: {e}. "
            "Check that the proxy is running and that --base-url points at it."
        ) from e

    if response.status_code in (404, 405):
        raise ValueError(
            f"POST {start_url} returned HTTP {response.status_code}. "
            "Either --base-url is wrong, or the proxy is older than this CLI and does not support "
            "the CLI SSO login flow; upgrade the proxy or use a CLI version that matches it."
        )
    if response.status_code != 200:
        detail: Final = _response_error_detail(response)
        raise ValueError(
            f"Starting CLI login failed: HTTP {response.status_code} from {start_url}"
            + (f": {detail}" if detail else "")
        )

    try:
        decoded: Final = _DECODED_JSON.validate_python(response.json())
    except ValueError:
        content_type: Final = response.headers.get("content-type", "unknown")
        raise ValueError(
            f"The proxy returned a non-JSON response from {start_url} (content-type: {content_type}). "
            "A proxy, load balancer, or auth gateway in front of LiteLLM may be intercepting the request. "
            f"Response starts with: {response.text[:200]!r}"
        )

    data: Final = require_get(decoded)
    login_id: Final = data.get("login_id")
    poll_secret: Final = data.get("poll_secret")
    user_code: Final = data.get("user_code")
    if isinstance(login_id, str) and isinstance(poll_secret, str) and isinstance(user_code, str):
        verification_uri_complete: Final = data.get("verification_uri_complete")
        if isinstance(verification_uri_complete, str):
            return {
                "login_id": login_id,
                "poll_secret": poll_secret,
                "user_code": user_code,
                "verification_uri_complete": verification_uri_complete,
            }
        return {"login_id": login_id, "poll_secret": poll_secret, "user_code": user_code}
    required_fields: Final[tuple[str, ...]] = ("login_id", "poll_secret", "user_code")
    missing_fields: Final = tuple(field for field in required_fields if not isinstance(data.get(field), str))
    raise ValueError(
        f"The response from {start_url} is missing required field(s): {', '.join(missing_fields)}. "
        "The proxy version may not match this CLI; upgrade whichever is older."
    )


def _get_cli_sso_poll_headers(poll_secret: str) -> dict[str, str]:
    return {"x-litellm-cli-poll-secret": poll_secret}


def _match_requested_team(teams: Sequence[CliTeam], requested_team: str | None) -> str | None:
    if not requested_team:
        return None
    named: Final = tuple((team.get("team_id"), team.get("team_alias")) for team in teams)
    if any(team_id == requested_team for team_id, _ in named):
        return requested_team
    by_alias: Final = tuple(team_id for team_id, team_alias in named if team_id and team_alias == requested_team)
    return by_alias[0] if len(by_alias) == 1 else None


def _poll_for_authentication(
    base_url: str, key_id: str, poll_secret: str, requested_team: str | None = None
) -> CliAuthResult | CliLoginFailure:
    """Poll the server for authentication completion and handle team selection."""
    poll_url: Final = f"{base_url}/sso/cli/poll/{key_id}"
    data: Final = _poll_for_ready_data(
        poll_url,
        headers=_get_cli_sso_poll_headers(poll_secret),
        pending_message="Still waiting for authentication...",
    )
    if not data:
        return LOGIN_TIMED_OUT
    user_id: Final = data.get("user_id")
    teams: Final = data.get("teams", [])
    if data.get("requires_team_selection"):
        normalized_teams: Final[list[CliTeam]] = _normalize_teams(teams, data.get("team_details"))
        if not normalized_teams:
            return CliLoginFailure("The proxy asked you to pick a team but sent no teams to pick from.")
        jwt_with_team: Final = _handle_team_selection_during_polling(
            base_url=base_url,
            key_id=key_id,
            poll_secret=poll_secret,
            teams=normalized_teams,
            requested_team=requested_team,
        )
        if isinstance(jwt_with_team, CliLoginFailure):
            return jwt_with_team
        return {
            "api_key": jwt_with_team,
            "user_id": user_id,
            "teams": teams,
            "team_id": None,
        }

    api_key: Final = data.get("key")
    team_id: Final = data.get("team_id")
    if team_id and len(teams) == 1:
        click.echo(f"\nAutomatically assigned to team: {team_id}")
    if not api_key:
        return CliLoginFailure("The proxy reported the sign-in as finished but sent no key.")
    return {
        "api_key": api_key,
        "user_id": user_id,
        "teams": teams,
        "team_id": team_id,
    }


def _handle_team_selection_during_polling(
    base_url: str, key_id: str, poll_secret: str, teams: list[CliTeam], requested_team: str | None = None
) -> str | CliLoginFailure:
    """Let the user pick one of their teams, then poll for the key the proxy mints for that team."""
    click.echo("\n" + "=" * 60)
    click.echo("Select a team for your CLI session...")

    matched_team_id: Final = _match_requested_team(teams, requested_team)
    if requested_team and matched_team_id is None:
        click.echo(f"Team '{requested_team}' was not found among your teams, pick one below.")
    team_id: Final = matched_team_id or _render_and_prompt_for_team_selection(teams)
    if isinstance(team_id, CliLoginFailure):
        return team_id
    click.echo(f"\nGenerating JWT for team: {team_id}")

    poll_url: Final = f"{base_url}/sso/cli/poll/{key_id}?team_id={team_id}"
    data: Final = _poll_for_ready_data(
        poll_url,
        headers=_get_cli_sso_poll_headers(poll_secret),
        pending_message="Still waiting for team authentication...",
        other_status_message="Waiting for team authentication to complete...",
        http_error_log_every=10,
    )
    if not data:
        return CliLoginFailure(f"Timed out waiting for the proxy to issue a key for team {team_id}.")
    jwt_token: Final = data.get("key")
    if not jwt_token:
        return CliLoginFailure(f"The proxy sent no key for team {team_id}.")
    click.echo(f"Successfully generated JWT for team: {team_id}")
    return jwt_token


def _render_and_prompt_for_team_selection(teams: list[CliTeam]) -> str | CliLoginFailure:
    """Render teams table and prompt user for a team selection."""
    # Display teams as a simple list, but prefer showing aliases where
    # available while still keeping the underlying IDs intact.
    console: Final = Console()
    table: Final = Table(title="Available Teams")
    table.add_column("Index", style="cyan", no_wrap=True)
    table.add_column("Team Name", style="magenta")
    table.add_column("Team ID", style="green")

    for i, team in enumerate(teams):
        team_id = str(team.get("team_id"))
        team_alias = team.get("team_alias") or team_id
        table.add_row(str(i + 1), team_alias, team_id)

    console.print(table)

    # Simple selection
    while True:
        try:
            prompt_response: str = click.prompt(
                "\nSelect a team by entering the index number (or 'skip' to use first team)",
                type=str,
            )
            choice = prompt_response.strip()

            if choice.lower() == "skip":
                return str(teams[0].get("team_id"))

            index = int(choice) - 1
            if 0 <= index < len(teams):
                selected_team = teams[index]
                team_id = str(selected_team.get("team_id"))
                team_alias = selected_team.get("team_alias") or team_id
                click.echo(f"\nSelected team: {team_alias} ({team_id})")
                return team_id

            click.echo(f"Invalid selection. Please enter a number between 1 and {len(teams)}")
        except ValueError:
            click.echo("Invalid input. Please enter a number or 'skip'")
        except click.Abort:
            click.echo(err=True)
            return TEAM_NOT_PICKED


def _claude_credential(base_url: str, api_key: str, renews: bool, stored: SecretSave) -> ClaudeCredential:
    """`print-token` renews from the stored record, so only a stored login with a refresh token gets the helper."""
    if not renews or isinstance(stored, (CredentialNotSaved, CredentialNotRecorded)):
        return StaticToken(api_key)
    helper: Final = lite_api_key_helper(base_url)
    if helper is None:
        click.echo("Could not find the `lite` command, so Claude Code cannot run it to renew this login's key.")
        return StaticToken(api_key)
    return helper


def _configure_claude_code(base_url: str, credential: ClaudeCredential, renews: bool) -> None:
    """Undoable with `lite unconfigure claude`. A static key expires with the login, so the flag is then the
    re-wire step of each login."""
    settings_path: Final = claude_settings_path(os.environ)
    try:
        configure_claude_settings(
            base_url,
            credential,
            KeepModel(),
            settings_path,
            configure_state_path(settings_path),
            settings_file_owners(settings_path),
        )
    except ClaudeSettingsError as e:
        raise click.ClickException(f"Logged in, but could not configure Claude Code: {e}")
    click.echo(f"\nConfigured Claude Code: {settings_path} now routes through {base_url.rstrip('/')}.")
    match credential:
        case ApiKeyHelper():
            click.echo(
                "Claude Code gets this login's key from `lite auth print-token`, which renews it before it expires."
            )
        case StaticToken():
            click.echo(
                f"This login's key is stored in the file, so run `{_login_command(renews)} --config-claude` again "
                "after it expires."
            )
            if not renews:
                click.echo("`lite login --pkce --config-claude` instead lets Claude Code renew the key on its own.")
        case _:
            assert_never(credential)
    click.echo(
        "Your other Claude Code settings were left untouched. Restart Claude Code to pick this up. "
        f"Undo with `lite unconfigure claude`; `lite configure claude --model` sets {STARTING_MODEL_ROLE}."
    )


def _guide_tool_setup(base_url: str, api_key: str, vault: SecretVault, *, renews: bool, saved: bool) -> bool:
    from .login_setup import guide_login

    try:
        key_provider: Final = stored_pkce_key_provider(base_url, api_key, vault) if renews and saved else None
        return guide_login(base_url, api_key, stored=saved, key_provider=key_provider)
    except (KeyboardInterrupt, EOFError):
        click.echo("\nSkipped tool setup.")
        return False


def _later_commands_get(record: CliTokenData, stored: SecretSave, vault: SecretVault) -> bool:
    """A keychain that took the new secret pairs it with the token file it could not replace, which still holds the
    earlier login's proxy, client and expiry. Later commands get this login only when that file already said the
    same. The save may move the stamp past the earlier login's, so the stamp is left out."""
    match stored:
        case CredentialNotSaved():
            return False
        case CredentialNotRecorded():
            login: Final = load_cli_token(vault=vault)
            expected: Final = CliTokenRecord.model_validate(record)
            return login is not None and login.model_copy(update={"timestamp": expected.timestamp}) == expected
        case _:
            return True


def _finish_login(
    base_url: str,
    record: CliTokenData,
    config_claude: bool,
    stored: SecretSave,
    *,
    saved: bool,
    renews: bool,
    guided: bool,
    vault: SecretVault,
) -> None:
    """Claude Code is configured from the key in hand, so it does not wait on the CLI's own store: a login whose
    token file or keychain refused it still has a usable key, and `--config-claude` asked for exactly that
    key to be written into settings.json."""
    from litellm.proxy.client.cli.interface import show_commands

    api_key: Final = record["key"]
    click.echo("\nLogin successful!")
    if not guided or not isinstance(stored, SecretStored):
        click.echo(storage_notice(stored))
    if config_claude:
        _configure_claude_code(base_url, _claude_credential(base_url, api_key, renews, stored), renews)
    launched: Final = guided and _guide_tool_setup(base_url, api_key, vault, renews=renews, saved=saved)
    if not saved and not launched:
        if config_claude:
            click.echo("Claude Code was configured with this key even though the CLI itself could not keep it.")
            return
        raise click.ClickException(
            "The new login was not fully saved, so later lite commands will not use it, "
            "or will stop using it when the earlier login expires."
        )
    if guided:
        return
    click.echo("You can now use the CLI without specifying --api-key")
    click.echo("\n" + "=" * 60)
    show_commands()


@contextmanager
def _locked_credentials() -> Generator[None, None, None]:
    try:
        lock: Final = cli_token_lock()
        lock.acquire()
    except (OSError, Timeout) as error:
        raise click.ClickException(
            "Could not lock the CLI credential store. No credential operation was started"
        ) from error
    try:
        yield
    finally:
        lock.release()


@_locked_credentials()
def _replace_stored_token(record: CliTokenData, http: Http, vault: SecretVault) -> tuple[SecretSave, bool]:
    previous: Final = _credentials_to_revoke(vault)
    stored: Final = save_token(record, vault=vault)
    saved: Final = _later_commands_get(record, stored, vault)
    if isinstance(stored, CredentialNotSaved):
        return stored, saved
    for login in previous:
        _revoke_the_replaced_login(login, http, click.echo)
    return stored, saved


def _revoke_the_replaced_login(login: Mapping[str, object], http: Http, report: Callable[[str], None]) -> None:
    revocation: Final = revoke_stored_credential(login, http)
    if revocation is not None:
        report(
            f"Could not revoke the previous login's refresh token on the proxy ({revocation.reason}); "
            "it expires on its own."
        )


_LOGIN_TEAM_ENVVAR: Final = "LITELLM_PROXY_TEAM"
_LOGIN_PKCE_ENVVAR: Final = "LITELLM_PROXY_LOGIN_PKCE"


def login_team_from_env() -> str | None:
    return os.environ.get(_LOGIN_TEAM_ENVVAR) or None


def login_pkce_from_env(default: bool) -> bool:
    raw: Final = os.environ.get(_LOGIN_PKCE_ENVVAR)
    if not raw:
        return default
    try:
        return click.BOOL.convert(raw, None, None)
    except click.BadParameter as e:
        raise click.BadParameter(e.message, param_hint=f"'--pkce' (env var: '{_LOGIN_PKCE_ENVVAR}')")


def _pkce_login(
    base_url: str, config_claude: bool, vault: SecretVault, team: str | None = None, *, guided: bool
) -> None:
    http: Final = requests.Session()
    credential: Final = run_pkce_login(base_url, http, echo=click.echo, team=team)
    if isinstance(credential, PkceFailure):
        raise click.ClickException(f"Authentication failed: {credential.reason}")
    record: Final = pkce_token_record(base_url, credential)
    stored, saved = _replace_stored_token(record, http, vault)
    if team:
        click.echo(f"Requested team '{team}'. This login is for team ID '{credential.team_id}'.")
    _finish_login(base_url, record, config_claude, stored, saved=saved, renews=True, guided=guided, vault=vault)


@click.command(name="login")
@click.option(
    "--config-claude",
    is_flag=True,
    default=False,
    help=(
        "After logging in, wire ~/.claude/settings.json so Claude Code routes through this proxy. A --pkce login "
        "gets an apiKeyHelper that renews the key; any other login writes the key itself, so run it again after "
        "the key expires. Unrelated settings are preserved."
    ),
)
@click.option(
    "--pkce/--no-pkce",
    default=None,
    help=(
        "Sign in with OAuth authorization code + PKCE through your system browser (loopback redirect), "
        "with a refresh token that renews the key automatically. Requires a proxy that serves "
        "/.well-known/litellm-cli-auth. Make it the default with `lite config set pkce true`. "
        f"[env var: {_LOGIN_PKCE_ENVVAR}]"
    ),
)
@click.option(
    "--team",
    default=None,
    envvar=_LOGIN_TEAM_ENVVAR,
    show_envvar=True,
    help=(
        "Team id or alias to attribute this login to. Skips the team pick when it matches one of your teams, "
        "otherwise you pick as usual."
    ),
)
@click.pass_context
def login(ctx: click.Context, config_claude: bool, pkce: bool | None, team: str | None) -> None:
    """Login to LiteLLM proxy using SSO authentication"""
    from litellm.constants import LITELLM_CLI_SOURCE_IDENTIFIER

    ctx_obj: Final = cli_context_obj(ctx)
    base_url: Final = ctx_obj["base_url"]
    guided: Final = (
        not config_claude
        and (ctx.parent is None or isinstance(ctx.parent.command, click.Group))
        and interactive_terminal()
    )
    if config_claude:
        settings_path: Final = claude_settings_path(os.environ)
        try:
            refuse_while_owned(settings_path, settings_file_owners(settings_path))
        except ClaudeSettingsError as e:
            raise click.ClickException(f"Cannot configure Claude Code, so not logging in: {e}")

    try:
        if pkce if pkce is not None else login_pkce_from_env(default=pkce_default()):
            _pkce_login(base_url, config_claude, context_secret_vault(ctx), team, guided=guided)
            return
        cli_sso_flow: Final = _start_cli_sso_flow(base_url=base_url)
        key_id: Final = cli_sso_flow["login_id"]
        poll_secret: Final = cli_sso_flow["poll_secret"]
        user_code: Final = cli_sso_flow["user_code"]

        browser_prefills_code: Final = isinstance(cli_sso_flow.get("verification_uri_complete"), str)
        sso_url: Final = f"{base_url}/sso/key/generate?" + urlencode(
            (
                ("source", LITELLM_CLI_SOURCE_IDENTIFIER),
                ("key", key_id),
                *((("user_code", user_code),) if browser_prefills_code else ()),
            )
        )

        click.echo(f"Opening browser to: {sso_url}")
        click.echo("Please complete the SSO authentication in your browser...")
        click.echo(
            f"Verification code: {user_code} (pre-filled in the browser, check it matches)"
            if browser_prefills_code
            else f"Verification code: {user_code}"
        )
        click.echo(f"Session ID: {key_id}")

        # Open browser
        webbrowser.open(sso_url)

        # Poll for authentication completion
        click.echo("Waiting for authentication...")

        auth_result: Final = _poll_for_authentication(
            base_url=base_url, key_id=key_id, poll_secret=poll_secret, requested_team=team
        )
        if isinstance(auth_result, CliLoginFailure):
            raise click.ClickException(auth_result.reason)

        api_key: Final = auth_result["api_key"]
        # Save token data. base_url is stored so we can verify origin
        # before reusing the key on a subsequent CLI invocation.
        vault: Final = context_secret_vault(ctx)
        record: Final[CliTokenData] = {
            "base_url": base_url.rstrip("/"),
            "key": api_key,
            "user_id": auth_result["user_id"] or "cli-user",
            "user_email": "unknown",
            "user_role": "cli",
            "auth_header_name": "Authorization",
            "jwt_token": "",
            "timestamp": time.time(),
        }
        stored, saved = _replace_stored_token(record, requests.Session(), vault)
        _finish_login(base_url, record, config_claude, stored, saved=saved, renews=False, guided=guided, vault=vault)

    except KeyboardInterrupt:
        click.echo(err=True)
        raise click.ClickException("Authentication cancelled by user.")
    except (click.ClickException, click.Abort, click.exceptions.Exit):
        raise
    except Exception as e:
        raise click.ClickException(f"Authentication failed: {e}") from e


def _revoke_before_logout(left: Mapping[str, object] | None, current: Mapping[str, object] | None, http: Http) -> None:
    """Revoke every login this logout ends, holding the logout back only for the one it signs out.

    An earlier login left in the keychain is the previous login once another one is current, so a
    proxy that cannot revoke it only earns the warning `lite login` gives, never a logout that the
    current proxy is ready to finish.
    """
    if left is None or current is None or _same_refresh_token(left, current):
        _revoke_the_login_or_keep_it(current if left is None else left, http)
        return
    _revoke_the_replaced_login(left, http, click.echo)
    _revoke_the_login_or_keep_it(current, http)


def _revoke_the_login_or_keep_it(token_data: Mapping[str, object] | None, http: Http) -> None:
    revocation: Final = None if token_data is None else revoke_stored_credential(token_data, http)
    match revocation:
        case RevocationUnavailable(reason=reason):
            raise click.ClickException(
                f"The proxy could not record the revocation ({reason}). Nothing was cleared; "
                "run `lite logout` again shortly."
            )
        case PkceFailure(reason=reason):
            click.echo(f"Could not revoke the refresh token on the proxy ({reason}); it expires on its own.")
        case None:
            pass
        case _:
            assert_never(revocation)


@click.command(name="logout")
@click.pass_context
@_locked_credentials()
def logout(ctx: click.Context):
    """Logout and clear stored authentication"""
    vault: Final = context_secret_vault(ctx)
    http: Final = requests.Session()
    left: Final = _login_left_in_keychain(vault)
    current: Final = load_token(vault=vault)
    _revoke_before_logout(left, current, http)

    path: Final = get_cli_token_file_path()
    match clear_cli_token(vault=vault):
        case SecretErased():
            click.echo("Logged out successfully. Authentication token cleared.")
        case CredentialNotCleared(detail=detail):
            click.echo(f"Your credential is still in {path}, which could not be removed: {detail}.")
            click.echo("Delete that file, or make the directory writable and run 'lite logout' again.")
        case LoginRecordNotMoved(detail=detail):
            click.echo(f"Not logged out. {path} could not be moved aside: {detail}.")
            click.echo(
                "Keep that file, since 'lite logout' needs it to revoke a login your OS keychain may still hold. "
                "Make its directory writable and run 'lite logout' again."
            )
        case SecretStranded():
            click.echo(STRANDED_CREDENTIAL_MESSAGE)
            click.echo("Unlock your keychain and run 'lite logout' again to clear it.")
        case KeyringNotInstalled():
            click.echo(UNCHECKED_KEYCHAIN_MESSAGE)
            click.echo(f"Install the keyring package with: {KEYRING_INSTALL_HINT}, then run 'lite logout' again.")
        case KeyringDisabled():
            click.echo(UNCHECKED_KEYCHAIN_MESSAGE)
            click.echo(f"Unset {DISABLE_KEYRING_ENV_VAR} and run 'lite logout' again to clear it.")
        case KeyringUnreachable():
            click.echo(UNCHECKED_KEYCHAIN_MESSAGE)
            click.echo("Unlock your keychain and run 'lite logout' again to clear it.")
    remove_launch_settings_files(claude_settings_path(os.environ).parent)


def _renewing_login_command(ctx_obj: CliContextObj | None) -> str:
    if ctx_obj is None or not ctx_obj.get("base_url_explicit"):
        return "lite login --pkce"
    return f"lite --base-url {ctx_obj['base_url'].rstrip('/')} login --pkce"


@click.command(name="print-token")
@click.option(
    "--otel-headers",
    is_flag=True,
    help="Print the token as the JSON headers Claude Code's `otelHeadersHelper` expects.",
)
@click.option(
    MCP_HEADERS_FLAG,
    is_flag=True,
    help="Print the token as the JSON headers an MCP headers helper sends to the gateway's MCP servers.",
)
@click.pass_context
def print_token(ctx: click.Context, otel_headers: bool = False, mcp_headers: bool = False):
    """Print a valid API token for this proxy.

    Designed to be used as Claude Code's `apiKeyHelper`
    (https://docs.claude.com/en/docs/claude-code/settings): stdout must
    contain only the token, so all diagnostics go to stderr. A token younger
    than `LITELLM_CLI_JWT_EXPIRATION_HOURS` (default 24h) is printed without
    asking the proxy. An older one is checked against the proxy and refused
    only if the proxy rejects it. A `lite login --pkce`
    token renews itself here first, and once a token has expired for good,
    run the same `lite login` command again.
    """
    if otel_headers and mcp_headers:
        raise click.UsageError("--otel-headers and --mcp-headers each print a different header, so pass only one.")
    vault: Final = context_secret_vault(ctx)
    token_data: Final = load_token(vault=vault)
    if not token_data:
        click.echo(f"Not authenticated. Run '{_renewing_login_command(_optional_cli_context_obj(ctx))}'.", err=True)
        sys.exit(1)

    # apiKeyHelper is invoked bare (no --base-url), so unless the caller
    # explicitly pointed us at a server, trust whichever one `lite login`
    # actually issued this token for -- that's the whole point of not
    # needing a wrapper command.
    ctx_obj: Final = cli_context_obj(ctx)
    issued_for_this_server: Final = token_data.get("base_url") == ctx_obj.get("base_url", "").rstrip("/")
    if ctx_obj.get("base_url_explicit") and not issued_for_this_server:
        click.echo(f"Not authenticated for this server. Run '{_renewing_login_command(ctx_obj)}'.", err=True)
        sys.exit(1)

    renews: Final = "refresh_token" in token_data
    if not renews and token_expired(token_data):
        click.echo(f"Token expired. Run '{_renewing_login_command(ctx_obj)}' again.", err=True)
        sys.exit(1)

    if token_data.get("key") is None:
        click.echo(keychain_unreadable_notice(vault, _renewing_login_command(ctx_obj)), err=True)
        sys.exit(1)

    stored_key: Final = token_data.get("key")
    fresh_stored_key: Final = stored_key if isinstance(stored_key, str) and is_cli_token_fresh(token_data) else None
    http: Final = requests.Session()
    api_key: Final = (
        ctx_obj.get("api_key") or fresh_stored_key
        if issued_for_this_server and ctx_obj.get("api_key_from_token_file")
        else fresh_api_key(
            token_data,
            _renewal_saver(vault, http),
            http,
            reload=_renewal_reader(vault),
            probe_store=probe_cli_token_store,
            warn=_warn,
            lock_failure=_raise_credential_error,
        )
    )
    store_refusal: Final = probe_cli_token_store() if renews and not api_key else None
    if not api_key:
        click.echo(
            f"Key expired and was not renewed, because {store_refusal.detail}. Fix that and run this command "
            "again. No refresh was attempted, so the stored refresh token was not used."
            if store_refusal is not None
            else f"Key expired. Run '{_renewing_login_command(ctx_obj)}' again.",
            err=True,
        )
        sys.exit(1)

    headers: Final = {MCP_API_KEY_HEADER if mcp_headers else "Authorization": f"Bearer {api_key}"}
    click.echo(json.dumps(headers) if otel_headers or mcp_headers else api_key)


@click.command(name="whoami")
@click.pass_context
def whoami(ctx: click.Context):
    """Show current authentication status"""
    vault: Final = context_secret_vault(ctx)
    token_data: Final = load_token(vault=vault)

    if not token_data:
        click.echo("Not authenticated. Run 'lite login' to authenticate.")
        return

    key_readable: Final = token_data.get("key") is not None
    click.echo("Authenticated" if key_readable else "Signed in, but the credential cannot be read")
    click.echo(f"User Email: {token_data.get('user_email') or 'Unknown'}")
    click.echo(f"User ID: {token_data.get('user_id') or 'Unknown'}")
    click.echo(f"User Role: {token_data.get('user_role') or 'Unknown'}")
    team_id: Final = token_data.get("team_id")
    if team_id:
        click.echo(f"Team ID: {team_id}")

    stamped: Final = token_data.get("timestamp")
    age_hours: Final = (time.time() - (stamped if isinstance(stamped, (int, float)) else 0.0)) / 3600
    click.echo(f"Token age: {age_hours:.1f} hours")

    if not key_readable:
        click.echo(keychain_unreadable_notice(vault))

    expires_at: Final = token_data.get("expires_at")
    if isinstance(expires_at, (int, float)):
        click.echo(_key_expiry_line(expires_at, renews="refresh_token" in token_data))
    elif token_expired(token_data):
        click.echo("Token expired. Run 'lite login' again.")


def token_expired(token_data: Mapping[str, object]) -> bool:
    if is_cli_token_fresh(token_data):
        return False
    if isinstance(token_data.get("expires_at"), (int, float)):
        return True
    return _proxy_rejects_key(token_data)


def _proxy_rejects_key(token_data: Mapping[str, object]) -> bool:
    key: Final = token_data.get("key")
    base_url: Final = token_data.get("base_url")
    if not isinstance(key, str) or not isinstance(base_url, str) or not base_url:
        return True
    try:
        response: Final = requests.get(
            f"{base_url}/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=_PROXY_KEY_CHECK_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return False
    return response.status_code in _PROXY_REJECTED_KEY_STATUSES


def _key_expiry_line(expires_at: float, renews: bool) -> str:
    remaining_hours: Final = (expires_at - time.time()) / 3600
    if remaining_hours <= 0:
        return f"Key expired. Run '{_login_command(renews)}' again"
    status: Final = f"Key expires in: {remaining_hours:.1f} hours"
    return f"{status}, renewed on next use" if renews else status


@click.group(name="auth")
def auth_group():
    """Manage CLI authentication (apiKeyHelper support, etc.)"""


auth_group.add_command(print_token)


# Export functions for use by other CLI commands
__all__ = ["auth_group", "login", "logout", "print_token", "prompt_team_selection", "whoami"]

# Export individual commands instead of grouping them
# login, logout, and whoami will be added as top-level commands
