"""
CLI Keyring Access

SDK-level access to the OS keychain (macOS Keychain, Windows Credential Manager,
Linux Secret Service) that holds the credential minted by `lite login`.

The `keyring` package is optional and imported lazily, so importing this module
never pulls it in. Every failure is returned as a value, naming which of the
ways the keychain can be out of reach applies, so callers can degrade to the
token file and tell the user what to do about it.

A write is only reported as stored once it has been read back, because keyring's
null backend, which `keyring --disable` and headless CI images both select,
accepts every write and keeps nothing. Writes are also pre-flighted with a
throwaway value, because a keychain can answer neither way and block forever.

A renewal parks the new secret in a staging entry before it replaces the live one,
because keyring replaces an entry on macOS by deleting it and then adding the new
one, and the proxy has already spent the refresh token that could mint another. A
renewal also pre-flights the keychain before it spends that token, so its first
keychain write after the proxy answers is the one that keeps the new secret.
"""

import hashlib
import os
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Final, Protocol, TypeAlias

from pydantic import ConfigDict, ValidationError

from litellm._logging import verbose_logger
from litellm.types.llms.base_model import LiteLLMBaseModel

KEYRING_SERVICE: Final = "litellm-cli"
KEYRING_ACCOUNT: Final = "credential"
KEYRING_STAGING_ACCOUNT: Final = "credential-staging"
KEYRING_PREFLIGHT_ACCOUNT: Final = "credential-preflight"
DISABLE_KEYRING_ENV_VAR: Final = "LITELLM_CLI_DISABLE_KEYRING"

_DISABLED_VALUES: Final = frozenset(("1", "true", "yes", "on"))
_PREFLIGHT_VALUE: Final = "preflight"
_PREFLIGHT_TIMEOUT_SECONDS: Final = 5.0


@dataclass(frozen=True, slots=True)
class SecretFound:
    blob: str
    staged: bool = False


@dataclass(frozen=True, slots=True)
class SecretMissing:
    pass


@dataclass(frozen=True, slots=True)
class SecretStored:
    pass


@dataclass(frozen=True, slots=True)
class SecretErased:
    pass


@dataclass(frozen=True, slots=True)
class SecretStranded:
    pass


@dataclass(frozen=True, slots=True)
class KeyringNotInstalled:
    pass


@dataclass(frozen=True, slots=True)
class KeyringDisabled:
    pass


@dataclass(frozen=True, slots=True)
class KeyringUnreachable:
    pass


@dataclass(frozen=True, slots=True)
class KeyringDiscardsWrites:
    pass


KeyringUnusable: TypeAlias = KeyringNotInstalled | KeyringDisabled | KeyringUnreachable
SecretRead: TypeAlias = SecretFound | SecretMissing | KeyringUnusable
SecretWrite: TypeAlias = SecretStored | KeyringUnusable | KeyringDiscardsWrites
SecretErase: TypeAlias = SecretErased | SecretStranded | KeyringUnusable


class SecretVault(Protocol):
    """The single slot holding the CLI credential's secret material."""

    def read(self) -> SecretRead: ...

    def prepare_write(self) -> None: ...

    def write(self, blob: str, *, renewal: bool = False) -> SecretWrite: ...

    def erase(self) -> SecretErase: ...


class KeyringApi(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str) -> None: ...

    def delete_password(self, service_name: str, username: str) -> None: ...


def _keyring_disabled() -> bool:
    return os.getenv(DISABLE_KEYRING_ENV_VAR, "").strip().lower() in _DISABLED_VALUES


def _import_keyring() -> KeyringApi | None:
    try:
        import keyring
    except ImportError:
        return None
    return keyring


def _keyring_api() -> KeyringApi | KeyringNotInstalled | KeyringDisabled:
    if _keyring_disabled():
        return KeyringDisabled()
    api: Final = _import_keyring()
    return KeyringNotInstalled() if api is None else api


def _answers_a_write(api: KeyringApi, timeout_seconds: float) -> bool:
    """Whether the keychain answers a write at all, asked with a value worth nothing.

    macOS derives the login keychain from `$HOME`, and `set_password` against a HOME with no usable
    one blocks forever with no timeout of its own. Containers, CI images, `sudo -H`, and service
    accounts all run there, and reads answer normally, so nothing cheaper tells them apart. Asking
    with a throwaway value keeps a keychain that never answers from taking `lite login` down with
    it, and keeps the real credential out of a store that might accept it long after we gave up.
    A keychain that refuses the probe outright still answered it, so only silence counts against it.
    """
    answered: Final = threading.Event()

    def ask() -> None:
        with suppress(Exception):
            api.set_password(KEYRING_SERVICE, KEYRING_PREFLIGHT_ACCOUNT, _PREFLIGHT_VALUE)
        answered.set()

    threading.Thread(target=ask, daemon=True, name="litellm-cli-keyring-preflight").start()
    return answered.wait(timeout_seconds)


def _forget_the_preflight(api: KeyringApi) -> None:
    """Take the throwaway probe back out. One the keychain refuses to give up costs the caller nothing."""
    with suppress(Exception):
        api.delete_password(KEYRING_SERVICE, KEYRING_PREFLIGHT_ACCOUNT)


def _retire_the_staged_copy(api: KeyringApi) -> None:
    """Take the staged copy back out once the live write has settled, and say so when the keychain keeps it.

    The next save replaces it, but a `lite logout` from a version before staging deletes only the live
    entry and would leave it behind.
    """
    try:
        api.delete_password(KEYRING_SERVICE, KEYRING_STAGING_ACCOUNT)
    except Exception:  # noqa: BLE001  # the live write already settled, so a copy left behind is reported, never raised
        verbose_logger.warning(
            "Could not remove the keychain entry %s/%s. The next save replaces it, and `lite logout` removes it",
            KEYRING_SERVICE,
            KEYRING_STAGING_ACCOUNT,
        )


class _StagedWrite(LiteLLMBaseModel):
    """A renewed secret parked before the live entry is replaced, with a fingerprint of the entry it replaces.

    The fingerprint tells a renewal that never finished apart from a later write that went to the live
    entry alone, such as a fresh login or one by a litellm version that predates staging.
    """

    model_config = ConfigDict(frozen=True)

    replaces: str | None
    secret: str


def _fingerprint(blob: str | None) -> str | None:
    return None if blob is None else hashlib.sha256(blob.encode()).hexdigest()


def _parse_staged_write(raw: str | None) -> _StagedWrite | None:
    if raw is None:
        return None
    try:
        return _StagedWrite.model_validate_json(raw)
    except ValidationError:
        return None


def _newest(live: str | None, staged: _StagedWrite | None) -> SecretFound | SecretMissing:
    """The live entry, unless a renewal staged a newer secret and never got to replace it.

    Only a renewal stages, so a staged secret continues the login the token file describes, and once
    the proxy has rotated the refresh token it is the only one left that the proxy still accepts. A staged
    copy the live entry already holds, left by a cleanup the keychain refused, is nothing pending.
    """
    if staged is not None and _still_pending(staged, live):
        return SecretFound(staged.secret, staged=True)
    return SecretMissing() if live is None else SecretFound(live)


def _still_pending(staged: _StagedWrite, live: str | None) -> bool:
    if live is None:
        return True
    return staged.secret != live and _fingerprint(live) == staged.replaces


def _holds_a_staged_copy(api: KeyringApi) -> bool:
    try:
        return api.get_password(KEYRING_SERVICE, KEYRING_STAGING_ACCOUNT) is not None
    except Exception:  # noqa: BLE001  # backends raise outside keyring.errors; a copy we cannot see is left alone
        return False


def _store(api: KeyringApi, account: str, value: str) -> SecretWrite:
    try:
        api.set_password(KEYRING_SERVICE, account, value)
        kept: Final = api.get_password(KEYRING_SERVICE, account)
    except Exception:  # noqa: BLE001  # a keychain that refuses the write falls back to the token file
        return KeyringUnreachable()
    return SecretStored() if kept == value else KeyringDiscardsWrites()


@dataclass(frozen=True, slots=True)
class _NoAnswer:
    """The keychain let a write time out, and the call is still blocked on a thread of its own"""


def _store_within(api: KeyringApi, account: str, value: str, timeout_seconds: float) -> SecretWrite | _NoAnswer:
    answer: Final[Future[SecretWrite]] = Future()

    def store() -> None:
        try:
            answer.set_result(_store(api, account, value))
        except BaseException as error:  # noqa: BLE001  # handed to the waiting caller, which raises it there
            answer.set_exception(error)

    threading.Thread(target=store, daemon=True, name="litellm-cli-keyring-stage").start()
    try:
        return answer.result(timeout=timeout_seconds)
    except FutureTimeout:
        return _NoAnswer()


def _delete_if_present(api: KeyringApi, account: str) -> None:
    if api.get_password(KEYRING_SERVICE, account) is not None:
        api.delete_password(KEYRING_SERVICE, account)


def _replace(api: KeyringApi, blob: str) -> SecretWrite:
    stored: Final = _store(api, KEYRING_ACCOUNT, blob)
    if isinstance(stored, SecretStored) and _holds_a_staged_copy(api):
        _retire_the_staged_copy(api)
    return stored


def _renew(api: KeyringApi, blob: str, stage_timeout_seconds: float) -> SecretWrite | _NoAnswer:
    """Stage the renewed secret, then replace the live entry with it.

    The pre-flight ran before the refresh request went out, and the keychain can stop answering while that
    request is out, so the staged write gets the pre-flight's timeout. A staged copy that lands after it never
    replaces the live entry, while a live write that lands late could erase a newer login, so the live write
    runs without one.
    """
    try:
        live: Final = api.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
        unfinished: Final = _parse_staged_write(api.get_password(KEYRING_SERVICE, KEYRING_STAGING_ACCOUNT))
    except Exception:  # noqa: BLE001  # backends raise outside keyring.errors; never break the SDK
        return KeyringUnreachable()
    newest: Final = _newest(live, unfinished)
    replaced: Final = newest.blob if isinstance(newest, SecretFound) else None
    if replaced is not None and replaced != live:
        promoted: Final = _store(api, KEYRING_ACCOUNT, replaced)
        if not isinstance(promoted, SecretStored):
            return promoted
    staging: Final = _StagedWrite(replaces=_fingerprint(replaced), secret=blob).model_dump_json()
    staged: Final = _store_within(api, KEYRING_STAGING_ACCOUNT, staging, stage_timeout_seconds)
    if not isinstance(staged, SecretStored):
        return staged
    stored: Final = _store(api, KEYRING_ACCOUNT, blob)
    if isinstance(stored, SecretStored):
        _retire_the_staged_copy(api)
    return stored


@dataclass(frozen=True, slots=True)
class KeyringVault:
    """The OS keychain, reached through the optional `keyring` package.

    A keychain that let the pre-flight time out is not asked anything else for the rest of the
    process. The probe that timed out is still sitting in the keychain on a thread of its own, and
    it holds the keychain against every later call, so the read after it would block on the main
    thread with no timeout to save it. One silence is answer enough.
    """

    preflight_timeout_seconds: float = _PREFLIGHT_TIMEOUT_SECONDS
    stopped_answering: threading.Event = field(default_factory=threading.Event, compare=False, repr=False)
    prepared: threading.Event = field(default_factory=threading.Event, compare=False, repr=False)

    def read(self) -> SecretRead:
        if self.stopped_answering.is_set():
            return KeyringUnreachable()
        api: Final = _keyring_api()
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled)):
            return api
        try:
            live: Final = api.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
            staged: Final = api.get_password(KEYRING_SERVICE, KEYRING_STAGING_ACCOUNT)
        except Exception:  # noqa: BLE001  # backends raise outside keyring.errors; never break the SDK
            return KeyringUnreachable()
        return _newest(live, _parse_staged_write(staged))

    def prepare_write(self) -> None:
        """Pre-flight the keychain for the next write now, before a renewal spends its refresh token.

        The probe and its cleanup are two keychain commits, and a process stopped after the proxy rotated
        the refresh token but before the new secret lands in the keychain is signed out once the old key
        expires. Running them first leaves the staged write as the first commit after the proxy answers.
        Only a renewal's write may skip its pre-flight on the strength of this one, and every renewal and
        every recovery of a staged copy runs this again first, so a refresh that fails leaves no stale
        pre-flight for a later write to trust.
        """
        if self.stopped_answering.is_set():
            return
        api: Final = _keyring_api()
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled)):
            return
        if self._answers_the_preflight(api):
            self.prepared.set()

    def _answers_the_preflight(self, api: KeyringApi) -> bool:
        if not _answers_a_write(api, self.preflight_timeout_seconds):
            self.stopped_answering.set()
            return False
        _forget_the_preflight(api)
        return True

    def write(self, blob: str, *, renewal: bool = False) -> SecretWrite:
        """Store the secret, reporting stored only once the keychain hands the same bytes back.

        A backend that accepts writes and keeps nothing, which is exactly what `keyring --disable`
        and `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring` select, raises nothing to
        distinguish itself. Reading the value back is the only way to tell it apart from a keychain
        that really stored the credential, and the caller is about to drop its own copy on our word.

        A renewal's secret is staged and read back before the live entry is touched, so a process
        stopped anywhere after that leaves it for the next read. A live write that fails keeps the
        staged copy, so a stop before the caller falls back to the token file still leaves the
        renewal. A secret an earlier stopped renewal left only in staging
        goes back into the live entry first, so replacing the staged copy never leaves it in neither.
        Any other write, a fresh login among them, goes to the live entry alone, since its staged copy
        would pair with a token file that still describes the login it replaces.

        The keychain is pre-flighted first, unless `prepare_write` just did it, because one that blocks
        rather than answering would otherwise hang `lite login` outright. A renewal's staged write that
        times out is a keychain that stopped answering, the same as a pre-flight that times out.
        """
        if self.stopped_answering.is_set():
            return KeyringUnreachable()
        api: Final = _keyring_api()
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled)):
            return api
        preflighted: Final = renewal and self.prepared.is_set()
        self.prepared.clear()
        if not preflighted and not self._answers_the_preflight(api):
            return KeyringUnreachable()
        if not renewal:
            return _replace(api, blob)
        renewed: Final = _renew(api, blob, self.preflight_timeout_seconds)
        if isinstance(renewed, _NoAnswer):
            self.stopped_answering.set()
            return KeyringUnreachable()
        return renewed

    def erase(self) -> SecretErase:
        """Remove our entries, reporting whether the keychain is guaranteed to be free of them.

        A keychain out of reach is never an erasure: the entry belongs to the OS, not to this
        install, so it outlives an uninstalled `keyring` package and a kill switch set after login.
        Those cases are reported apart from a confirmed entry that would not delete, because only
        the caller knows whether this machine ever put a secret in a keychain.

        A staged write goes too, since the next read would otherwise hand back the login this ended.
        """
        match self.read():
            case KeyringNotInstalled() | KeyringDisabled() | KeyringUnreachable() as unusable:
                return unusable
            case SecretMissing():
                return SecretErased()
            case SecretFound():
                return self._delete()

    def _delete(self) -> SecretErase:
        api: Final = _keyring_api()
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled)):
            return api
        try:
            _delete_if_present(api, KEYRING_ACCOUNT)
            _delete_if_present(api, KEYRING_STAGING_ACCOUNT)
        except Exception:  # noqa: BLE001  # report the failure as a value so `lite logout` can warn
            return SecretStranded()
        return SecretErased()


SYSTEM_KEYRING: Final[SecretVault] = KeyringVault()
