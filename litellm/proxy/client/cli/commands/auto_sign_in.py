import os
import re
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Final, Literal, Protocol

import click
import requests
from filelock import FileLock, Timeout
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.cli_token_utils import get_cli_token_file_path, load_cli_token
from litellm.litellm_core_utils.secret_redaction import redact_string

from ...exceptions import UnauthorizedError
from .auth import context_secret_vault, replace_stored_token, storage_notice
from .pkce_login import LOGIN_TIMEOUT_SECONDS, PkceCredential, PkceFailure, pkce_token_record, run_pkce_login


class BrowserSignIn(Protocol):
    def unavailable_because(self) -> PkceFailure | None: ...

    def __call__(self, base_url: str, echo: Callable[[str], None]) -> PkceCredential | PkceFailure: ...


class SignInLock(Protocol):
    def acquire(self, timeout: float) -> object: ...

    def release(self) -> object: ...


_TEXT_MODE_BROWSERS: Final = frozenset({"www-browser", "links", "elinks", "lynx", "w3m"})
_SSH_SESSION_VARIABLES: Final = ("SSH_CONNECTION", "SSH_TTY")
_DISPLAY_VARIABLES: Final = ("DISPLAY", "WAYLAND_DISPLAY")
_CI_VENDOR_VARIABLES: Final = (
    "JENKINS_URL",
    "TEAMCITY_VERSION",
    "TF_BUILD",
    "CODEBUILD_BUILD_ID",
    "bamboo_planKey",
    "CONTINUOUS_INTEGRATION",
)
_SIGNED_IN_LOGIN_WITHOUT_KEY_ROW: Final = HTTPStatus.NOT_FOUND
_WAIT_FOR_ANOTHER_SIGN_IN_SECONDS: Final = LOGIN_TIMEOUT_SECONDS + 60
_PROXY_REASON_CHARS: Final = 500
_NO_PROXY_REASON: Final = "no printable reason"
_UNPRINTABLE_CHARACTERS: Final = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffd]")


def _ci_variable(environ: Mapping[str, str]) -> str | None:
    ci: Final = environ.get("CI", "").strip().lower()
    if ci in {"0", "false"}:
        return None
    if ci:
        return "CI"
    return next((name for name in _CI_VENDOR_VARIABLES if environ.get(name)), None)


def _ssh_session_without_a_display(environ: Mapping[str, str]) -> bool:
    over_ssh: Final = any(environ.get(name) for name in _SSH_SESSION_VARIABLES)
    return over_ssh and not any(environ.get(name) for name in _DISPLAY_VARIABLES)


_OPEN_URL_IN_BROWSER: Final = (
    "import sys, webbrowser; "
    "sys.exit(0 if any(webbrowser.get(name).open(sys.argv[1]) for name in sys.argv[2:] or [None]) else 1)"
)


def open_browser_detached(url: str, browsers: Sequence[str]) -> PkceFailure | None:
    launcher: Final = subprocess.run(
        (sys.executable, "-I", "-c", _OPEN_URL_IN_BROWSER, url, *browsers),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return None if launcher.returncode == 0 else PkceFailure("the web browser did not open")


def _live_environ() -> Mapping[str, str]:
    return os.environ


def _listed_browsers(environ: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(name for name in environ.get("BROWSER", "").split(os.pathsep) if name)


def _locate_browser(
    find_browser: Callable[[str | None], webbrowser.BaseBrowser], name: str | None
) -> webbrowser.BaseBrowser | None:
    try:
        return find_browser(name)
    except webbrowser.Error:
        return None


def _shows_a_window(browser: webbrowser.BaseBrowser) -> bool:
    return Path(getattr(browser, "name", "")).name not in _TEXT_MODE_BROWSERS


@dataclass(frozen=True, slots=True)
class PkceBrowserSignIn:
    find_browser: Callable[[str | None], webbrowser.BaseBrowser] = webbrowser.get
    environ: Mapping[str, str] = field(default_factory=_live_environ)
    open_browser: Callable[[str, Sequence[str]], object] = open_browser_detached

    def _browsers_to_open(self) -> tuple[str, ...] | PkceFailure:
        names: Final = _listed_browsers(self.environ) or (None,)
        located: Final = tuple(
            (name, browser) for name in names if (browser := _locate_browser(self.find_browser, name)) is not None
        )
        if not located:
            return PkceFailure("no web browser is available on this machine")
        windowed: Final = tuple(name for name, browser in located if _shows_a_window(browser))
        if not windowed:
            return PkceFailure("the web browser is a text-mode one, which lite cannot show while a command waits")
        return tuple(name for name in windowed if name is not None)

    def unavailable_because(self) -> PkceFailure | None:
        ci_variable: Final = _ci_variable(self.environ)
        if ci_variable is not None:
            return PkceFailure(f"the {ci_variable} environment variable is set, so lite does not open a browser")
        if not _listed_browsers(self.environ) and _ssh_session_without_a_display(self.environ):
            return PkceFailure(
                "this is an SSH session without a display, so a browser would open where you cannot see it"
            )
        browsers: Final = self._browsers_to_open()
        return browsers if isinstance(browsers, PkceFailure) else None

    def __call__(self, base_url: str, echo: Callable[[str], None]) -> PkceCredential | PkceFailure:
        browsers: Final = self._browsers_to_open()
        if isinstance(browsers, PkceFailure):
            return browsers
        echo(
            f"lite is opening your browser to sign in and waits up to {LOGIN_TIMEOUT_SECONDS // 60} minutes "
            "for you to approve it. "
            "A shell or agent that stops commands sooner should run this one with a longer timeout."
        )
        return run_pkce_login(
            base_url, requests.Session(), open_browser=lambda url: self.open_browser(url, browsers), echo=echo
        )


class _SignInContext(TypedDict):
    base_url: ReadOnly[str]
    api_key: ReadOnly[NotRequired[str | None]]
    api_key_from_token_file: ReadOnly[NotRequired[bool]]
    browser_sign_in: ReadOnly[NotRequired[BrowserSignIn]]
    sign_in_lock: ReadOnly[NotRequired[Callable[[], SignInLock]]]


class _SignInContextView(Protocol):
    @property
    def obj(self) -> _SignInContext | None: ...


class _ApiKeySlot(Protocol):
    def __setitem__(self, key: Literal["api_key"], value: str, /) -> None: ...


class _ApiKeySlotView(Protocol):
    @property
    def obj(self) -> _ApiKeySlot: ...


def _sign_in_context(view: _SignInContextView) -> _SignInContext | None:
    return view.obj


def _api_key_slot(view: _ApiKeySlotView) -> _ApiKeySlot:
    return view.obj


@dataclass(frozen=True, slots=True)
class _Completed:
    value: object


@dataclass(frozen=True, slots=True)
class _Unauthorized:
    error: UnauthorizedError


def _attempt(run: Callable[[click.Context], object], ctx: click.Context) -> _Completed | _Unauthorized:
    try:
        return _Completed(run(ctx))
    except UnauthorizedError as error:
        return _Unauthorized(error)


def _attempt_with_key(
    run: Callable[[click.Context], object], ctx: click.Context, api_key: str
) -> _Completed | _Unauthorized:
    slot: Final = _api_key_slot(ctx)
    slot["api_key"] = api_key
    return _attempt(run, ctx)


def _echo_to_stderr(message: str) -> None:
    click.echo(message, err=True)


def _newer_stored_key(ctx: click.Context, base_url: str, rejected_key: str | None) -> str | None:
    login: Final = load_cli_token(vault=context_secret_vault(ctx))
    if login is None or login.base_url != base_url.rstrip("/"):
        return None
    if not login.key or login.key == rejected_key:
        return None
    expired: Final = login.expires_at is not None and time.time() >= login.expires_at
    return None if expired else login.key


def _displayable(text: str) -> str:
    normalized: Final = text.replace("\r\n", "\n").strip()
    return "" if _UNPRINTABLE_CHARACTERS.search(normalized) else redact_string(normalized)


def _proxy_reason(error: UnauthorizedError) -> str:
    original: Final = error.orig_exception
    response: Final = original.response if isinstance(original, requests.HTTPError) else None
    body: Final = response.content.decode("utf-8", errors="replace") if response is not None else ""
    reason: Final = _displayable(body) or _displayable(str(error)) or _NO_PROXY_REASON
    return reason if len(reason) <= _PROXY_REASON_CHARS else f"{reason[:_PROXY_REASON_CHARS]}..."


def _sign_in_failure(base_url: str, failure: PkceFailure) -> str:
    if failure.proxy_predates_pkce:
        return (
            f"The proxy at {base_url} has no browser sign-in for lite, so it is likely older than v1.99.0. "
            "Upgrade it, run `lite login` if it uses SSO, or set LITELLM_PROXY_API_KEY."
        )
    return (
        f"Could not sign in to {base_url} through the browser: {failure.reason}. "
        "Run `lite login --pkce` from a terminal on a machine with a browser, `lite login` on one without, "
        "or set LITELLM_PROXY_API_KEY."
    )


def _sign_in(ctx: click.Context, base_url: str, sign_in: BrowserSignIn, rejected_key: str | None) -> str:
    _echo_to_stderr(f"The proxy at {base_url} needs a sign-in.")
    credential: Final = sign_in(base_url, _echo_to_stderr)
    if isinstance(credential, PkceFailure):
        raise click.ClickException(_sign_in_failure(base_url, credential))
    other_proxy: Final = _login_for_another_proxy(ctx, base_url)
    if other_proxy is not None:
        _echo_to_stderr(
            f"A login for {other_proxy} was stored while this sign-in waited, so lite kept it "
            f"and used this sign-in for `{ctx.command_path}` only."
        )
        return credential.access_token
    if _newer_stored_key(ctx, base_url, rejected_key) is not None:
        _echo_to_stderr(
            f"A newer login for {base_url} was stored while this sign-in waited, so lite kept it "
            f"and used this sign-in for `{ctx.command_path}` only."
        )
        return credential.access_token
    stored, _ = replace_stored_token(
        pkce_token_record(base_url, credential), requests.Session(), context_secret_vault(ctx)
    )
    _echo_to_stderr(storage_notice(stored))
    _echo_to_stderr(f"Signed in. Continuing `{ctx.command_path}`.")
    return credential.access_token


def _proxy_accepts(base_url: str, api_key: str) -> bool:
    try:
        response: Final = requests.get(
            f"{base_url.rstrip('/')}/key/info", headers={"Authorization": f"Bearer {api_key}"}, timeout=10
        )
    except requests.RequestException:
        return False
    return response.ok or response.status_code == _SIGNED_IN_LOGIN_WITHOUT_KEY_ROW


def _sign_in_lock() -> SignInLock:
    return FileLock(Path(get_cli_token_file_path()).with_name("sign-in.lock"))


def _try_to_lock(lock: SignInLock, timeout: float) -> Literal["held", "busy", "unlockable"]:
    try:
        lock.acquire(timeout=timeout)
    except Timeout:
        return "busy"
    except OSError:
        return "unlockable"
    return "held"


def _lock_sign_in(lock: SignInLock) -> Literal["held", "waited", "unlockable"]:
    first_try: Final = _try_to_lock(lock, timeout=0)
    if first_try != "busy":
        return first_try
    _echo_to_stderr(
        "Another lite command is waiting for a browser sign-in, so this one waits for it instead of opening a second one."
    )
    match _try_to_lock(lock, timeout=_WAIT_FOR_ANOTHER_SIGN_IN_SECONDS):
        case "held":
            return "waited"
        case "unlockable":
            return "unlockable"
        case "busy":
            raise click.ClickException(
                "Another lite command has been waiting for a browser sign-in for over "
                f"{_WAIT_FOR_ANOTHER_SIGN_IN_SECONDS // 60} minutes, so this one stopped waiting. "
                "Finish or stop that sign-in, then run this command again."
            )


@contextmanager
def _sign_in_lock_held(lock: SignInLock) -> Generator[bool]:
    outcome: Final = _lock_sign_in(lock)
    if outcome == "unlockable":
        yield False
        return
    try:
        yield outcome == "waited"
    finally:
        lock.release()


def _login_for_another_proxy(ctx: click.Context, base_url: str) -> str | None:
    login: Final = load_cli_token(vault=context_secret_vault(ctx))
    if login is None or not login.base_url or login.base_url == base_url.rstrip("/"):
        return None
    return login.base_url


def _rerun_after_sign_in(
    run: Callable[[click.Context], object], ctx: click.Context, context: _SignInContext, error: UnauthorizedError
) -> object:
    base_url: Final = context["base_url"]
    if not context.get("api_key_from_token_file", False):
        raise click.ClickException(
            f"The proxy at {base_url} refused `{ctx.command_path}` with HTTP 401 for the API key from --api-key "
            "or LITELLM_PROXY_API_KEY. Check that the key is valid and has the role this command needs, "
            f"or unset both to sign in through your browser instead. The proxy said: {_proxy_reason(error)}"
        )
    rejected_key: Final = context.get("api_key")
    if rejected_key is not None and _proxy_accepts(base_url, rejected_key):
        raise click.ClickException(
            f"The proxy at {base_url} accepts your stored login but refused `{ctx.command_path}` with HTTP 401, "
            "so it likely lacks the role this command needs. Set LITELLM_PROXY_API_KEY to a key that has it. "
            f"The proxy said: {_proxy_reason(error)}"
        )
    sign_in: Final = context.get("browser_sign_in") or PkceBrowserSignIn()
    unavailable: Final = sign_in.unavailable_because()
    if unavailable is not None:
        _echo_to_stderr(f"The proxy at {base_url} needs a sign-in.")
        raise click.ClickException(_sign_in_failure(base_url, unavailable))
    with _sign_in_lock_held(context.get("sign_in_lock", _sign_in_lock)()) as waited_for_another_sign_in:
        return _rerun_once_signed_in(run, ctx, base_url, sign_in, rejected_key, waited_for_another_sign_in)


def _rerun_once_signed_in(
    run: Callable[[click.Context], object],
    ctx: click.Context,
    base_url: str,
    sign_in: BrowserSignIn,
    rejected_key: str | None,
    waited_for_another_sign_in: bool,
) -> object:
    stored_key: Final = _newer_stored_key(ctx, base_url, rejected_key)
    retried: Final = None if stored_key is None else _attempt_with_key(run, ctx, stored_key)
    if isinstance(retried, _Completed):
        return retried.value
    other_proxy: Final = _login_for_another_proxy(ctx, base_url)
    if other_proxy is not None:
        raise click.ClickException(
            f"The proxy at {base_url} needs a sign-in, but lite keeps one stored login and it is for {other_proxy}, "
            f"so lite did not replace it on its own. Run `lite --base-url {base_url} login --pkce` to switch proxies, "
            "or set LITELLM_PROXY_API_KEY."
        )
    if waited_for_another_sign_in:
        raise click.ClickException(
            "The browser sign-in another lite command started ended while this one waited, "
            f"and the proxy at {base_url} still refuses `{ctx.command_path}`, so lite did not open a second one. "
            "Run the command again to sign in."
        )
    match _attempt_with_key(run, ctx, _sign_in(ctx, base_url, sign_in, stored_key or rejected_key)):
        case _Completed(value=value):
            return value
        case _Unauthorized(error=error):
            raise click.ClickException(
                f"The proxy at {base_url} refused `{ctx.command_path}` with HTTP 401 again after the browser sign-in, "
                "so the signed-in user likely lacks the role this command needs. "
                f"Set LITELLM_PROXY_API_KEY to a key that has it. The proxy said: {_proxy_reason(error)}"
            )


class SignInOnUnauthorizedCommand(click.Command):
    def invoke(self, ctx: click.Context) -> object:
        run: Final = super().invoke
        match _attempt(run, ctx):
            case _Completed(value=value):
                return value
            case _Unauthorized(error=error):
                context: Final = _sign_in_context(ctx)
                if context is None:
                    raise error
                return _rerun_after_sign_in(run, ctx, context, error)


class SignInOnUnauthorizedGroup(click.Group):
    command_class = SignInOnUnauthorizedCommand
