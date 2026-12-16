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
"""

import os
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol, TypeAlias
from uuid import uuid4

from litellm.litellm_core_utils.private_json import write_private_bytes

KEYRING_SERVICE: Final = "litellm-cli"
KEYRING_ACCOUNT: Final = "credential"
KEYRING_PREFLIGHT_ACCOUNT: Final = "credential-preflight"
DISABLE_KEYRING_ENV_VAR: Final = "LITELLM_CLI_DISABLE_KEYRING"

_DISABLED_VALUES: Final = frozenset(("1", "true", "yes", "on"))
_PREFLIGHT_VALUE: Final = "preflight"
_PREFLIGHT_TIMEOUT_SECONDS: Final = 5.0
_KEYCHAIN_ID_ACCOUNT: Final = "local-proxy-keychain-id"
_SYSTEM_BACKENDS: Final = frozenset(
    (
        ("keyring.backends.macOS", "Keyring"),
        ("keyring.backends.Windows", "WinVaultKeyring"),
        ("keyring.backends.SecretService", "Keyring"),
        ("keyring.backends.libsecret", "Keyring"),
        ("keyring.backends.kwallet", "DBusKeyring"),
        ("keyring.backends.kwallet", "DBusKeyringKWallet4"),
    )
)


@dataclass(frozen=True, slots=True)
class SecretFound:
    blob: str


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

    def write(self, blob: str) -> SecretWrite: ...

    def erase(self) -> SecretErase: ...


class KeyringApi(Protocol):
    def get_password(self, service_name: str, username: str, /) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str, /) -> None: ...

    def delete_password(self, service_name: str, username: str, /) -> None: ...


def _keyring_disabled() -> bool:
    return os.getenv(DISABLE_KEYRING_ENV_VAR, "").strip().lower() in _DISABLED_VALUES


def _import_keyring() -> KeyringApi | None:
    try:
        import keyring
    except ImportError:
        return None
    return keyring


def _system_keyring_api() -> KeyringApi | KeyringUnreachable:
    try:
        from keyring import get_keyring
        from keyring.backends.chainer import ChainerBackend

        selected: Final = get_keyring()
        # A chainer can fall back to third-party file storage. Use an OS backend directly.
        backends: Final = selected.backends if isinstance(selected, ChainerBackend) else (selected,)
        for backend in backends:
            cls = type(backend)
            if (cls.__module__, cls.__name__) in _SYSTEM_BACKENDS:
                return backend
    except Exception:  # noqa: BLE001  # backend discovery is allowed to fail on headless machines
        return KeyringUnreachable()
    return KeyringUnreachable()


def _keyring_api(require_system_backend: bool = False) -> KeyringApi | KeyringUnusable:
    if _keyring_disabled():
        return KeyringDisabled()
    api: Final = _import_keyring()
    if api is None:
        return KeyringNotInstalled()
    return _system_keyring_api() if require_system_backend else api


def _read_keychain_id(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii")
    except FileNotFoundError:
        return None


@dataclass(frozen=True, slots=True)
class KeyringVault:
    """The OS keychain, reached through the optional `keyring` package.

    A timed-out write probe can hold the keychain against later calls. Refuse those calls while the
    probe is still running, then let the next operation retry once the probe has returned.
    """

    preflight_timeout_seconds: float = _PREFLIGHT_TIMEOUT_SECONDS
    account: str = KEYRING_ACCOUNT
    require_system_backend: bool = False
    keychain_id_path: Callable[[], Path] | None = None
    _preflight: threading.Lock = field(default_factory=threading.Lock, init=False, compare=False, repr=False)

    def _api(self, *, for_write: bool = False) -> KeyringApi | KeyringUnusable:
        if self._preflight.locked():
            return KeyringUnreachable()
        path_for: Final = self.keychain_id_path
        api: Final = _keyring_api(self.require_system_backend or path_for is not None)
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled, KeyringUnreachable)):
            return api
        if path_for is not None:
            return self._bound_api(api, path_for(), for_write=for_write)
        return KeyringUnreachable() if for_write and not self._answers_a_write(api) else api

    def _bound_api(self, api: KeyringApi, path: Path, *, for_write: bool) -> KeyringApi | KeyringUnreachable:
        try:
            saved: Final = _read_keychain_id(path)
        except (OSError, UnicodeError):
            return KeyringUnreachable()
        if saved is None and not for_write:
            return api
        try:
            # The backend class can be the same across different keychain collections.
            current: Final = api.get_password(KEYRING_SERVICE, _KEYCHAIN_ID_ACCOUNT)
            if saved is not None and (not saved or current != saved):
                return KeyringUnreachable()
            if for_write and not self._answers_a_write(api):
                return KeyringUnreachable()
            if saved is None:
                identifier: Final = current or uuid4().hex
                if not current:
                    api.set_password(KEYRING_SERVICE, _KEYCHAIN_ID_ACCOUNT, identifier)
                    if api.get_password(KEYRING_SERVICE, _KEYCHAIN_ID_ACCOUNT) != identifier:
                        return KeyringUnreachable()
                # Bind the relay to this collection before any credential can be written.
                write_private_bytes(str(path), identifier.encode("ascii"))
        except Exception:  # noqa: BLE001  # keyring and file failures both leave the collection unverified
            return KeyringUnreachable()
        return api

    def _answers_a_write(self, api: KeyringApi) -> bool:
        # On macOS a write can block indefinitely without a usable login keychain. Probe with a
        # throwaway value so a late write cannot save a credential after the caller has given up.
        if not self._preflight.acquire(blocking=False):
            return False

        def ask() -> None:
            try:
                with suppress(Exception):
                    api.set_password(KEYRING_SERVICE, KEYRING_PREFLIGHT_ACCOUNT, _PREFLIGHT_VALUE)
                with suppress(Exception):
                    api.delete_password(KEYRING_SERVICE, KEYRING_PREFLIGHT_ACCOUNT)
            finally:
                self._preflight.release()

        probe: Final = threading.Thread(target=ask, daemon=True, name="litellm-cli-keyring-preflight")
        try:
            probe.start()
        except RuntimeError:
            self._preflight.release()
            return False
        probe.join(self.preflight_timeout_seconds)
        return not probe.is_alive()

    def read(self) -> SecretRead:
        api: Final = self._api()
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled, KeyringUnreachable)):
            return api
        return self._read(api)

    def _read(self, api: KeyringApi) -> SecretFound | SecretMissing | KeyringUnreachable:
        try:
            blob: Final = api.get_password(KEYRING_SERVICE, self.account)
        except Exception:  # noqa: BLE001  # backends raise outside keyring.errors; never break the SDK
            return KeyringUnreachable()
        return SecretMissing() if blob is None else SecretFound(blob)

    def write(self, blob: str) -> SecretWrite:
        """Store the secret, reporting stored only once the keychain hands the same bytes back.

        A backend that accepts writes and keeps nothing, which is exactly what `keyring --disable`
        and `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring` select, raises nothing to
        distinguish itself. Reading the value back is the only way to tell it apart from a keychain
        that really stored the credential, and the caller is about to drop its own copy on our word.

        The keychain is pre-flighted first, because one that blocks rather than answering would
        otherwise hang `lite login` outright.
        """
        api: Final = self._api(for_write=True)
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled, KeyringUnreachable)):
            return api
        try:
            api.set_password(KEYRING_SERVICE, self.account, blob)
        except Exception:  # noqa: BLE001  # a keychain that refuses the write falls back to the token file
            return KeyringUnreachable()
        if not self._preflight.locked() and self._read(api) == SecretFound(blob):
            return SecretStored()
        return KeyringDiscardsWrites()

    def erase(self) -> SecretErase:
        """Remove our entry, reporting whether the keychain is guaranteed to be free of it.

        A keychain out of reach is never an erasure: the entry belongs to the OS, not to this
        install, so it outlives an uninstalled `keyring` package and a kill switch set after login.
        Those cases are reported apart from a confirmed entry that would not delete, because only
        the caller knows whether this machine ever put a secret in a keychain.
        """
        api: Final = self._api()
        if isinstance(api, (KeyringNotInstalled, KeyringDisabled, KeyringUnreachable)):
            return api
        result: Final = self._read(api)
        if isinstance(result, KeyringUnreachable):
            return result
        if isinstance(result, SecretMissing):
            return SecretErased()
        try:
            api.delete_password(KEYRING_SERVICE, self.account)
        except Exception:  # noqa: BLE001  # report the failure as a value so `lite logout` can warn
            return SecretStranded()
        return SecretErased()


SYSTEM_KEYRING: Final[SecretVault] = KeyringVault()
