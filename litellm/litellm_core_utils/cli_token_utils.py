"""
CLI Token Utilities

SDK-level utilities for reading the credential minted by `lite login`.

Non-secret metadata lives in ~/.litellm/token.json. The secret material (the
bearer key, the refresh token that renews it, and a JWT when one is issued)
lives in the OS keychain when the machine has one, and in that same 0600 file
otherwise. This module hides the split from callers, and migrates a plaintext
file into the keychain the first time it reads one.

This module has no dependencies on proxy code and can be safely imported at the SDK level.
"""

import math
import os
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeAlias

from filelock import FileLock, Timeout
from pydantic import ConfigDict, ValidationError

from litellm.litellm_core_utils.cli_keyring import (
    SYSTEM_KEYRING,
    KeyringDisabled,
    KeyringNotInstalled,
    KeyringUnreachable,
    SecretErase,
    SecretErased,
    SecretFound,
    SecretMissing,
    SecretStored,
    SecretStranded,
    SecretVault,
    SecretWrite,
)
from litellm.litellm_core_utils.private_json import (
    commit_staged_json,
    discard_staged_json,
    ensure_private_dir,
    overwrite_private_json,
    stage_private_json,
    write_private_bytes,
    write_private_json,
)
from litellm.types.llms.base_model import LiteLLMBaseModel


@dataclass(frozen=True, slots=True)
class CredentialNotLoaded:
    detail: str


@dataclass(frozen=True, slots=True)
class CredentialNotSaved:
    """The credential was minted but no store would keep it, so this machine has none.

    Nothing was touched on the way to this, so a login that already worked still does.
    """

    detail: str


@dataclass(frozen=True, slots=True)
class CredentialNotRecorded:
    """The keychain took the credential, but the file that names it could not be replaced.

    The keychain holds one entry, so the secret that was there is already gone and no rollback
    brings it back. Removing the new one as well would only turn a login this machine may still
    be able to use into no login at all, so it stays, and the user is told what is where.
    """


@dataclass(frozen=True, slots=True)
class CredentialNotCleared:
    """The token file still holds the secret, because it could not be removed or rewritten.

    Logging out of the keychain is only half of it. A `~/.litellm` that refuses both the scrubbed
    rewrite and the removal leaves the credential readable on disk, which is the one thing a logout
    is for, so it is reported instead of being counted as a clean sweep.
    """

    detail: str


@dataclass(frozen=True, slots=True)
class LoginRecordNotMoved:
    """The token file of a login the keychain kept could not be moved aside as the note.

    The file holds no secret, but it is the record a later logout pairs with the keychain entry to
    revoke that login, so deleting it would leave the login live. It stays until its directory
    takes the rename.
    """

    detail: str


SecretSave: TypeAlias = SecretWrite | CredentialNotSaved | CredentialNotRecorded

SecretClear: TypeAlias = SecretErase | CredentialNotCleared | LoginRecordNotMoved


class CliTokenRecord(LiteLLMBaseModel):
    """A stored CLI credential.

    `key is None` means the metadata was found but the secret could not be
    produced: the keychain holds nothing for us, or we could not reach it.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    base_url: str = ""
    key: str | None = None
    user_id: str = ""
    user_email: str = ""
    user_role: str = ""
    auth_header_name: str = "Authorization"
    jwt_token: str = ""
    timestamp: float = 0.0
    expires_at: float | None = None
    refresh_token: str | None = None


class CliTokenSecret(LiteLLMBaseModel):
    """The secret material as stored in the OS keychain.

    `base_url` is duplicated from the metadata file purely as a pairing tag: a
    secret minted for one server is never handed to another, even if the
    metadata file is edited underneath us. `timestamp` is the sign-in this
    secret came from, which is what decides it against a secret still on disk.

    Every field a thief could sign in with belongs here, which is why the
    refresh token is one of them: it buys a fresh key from the proxy on demand,
    so leaving it on disk would leave the login readable there. `key` is
    optional because the file can hold a refresh token without one, and moving
    that into the keychain must not invent a key to go with it. `expires_at`
    travels with the key, because a save stopped after the keychain took it
    leaves the file describing the key it replaced.
    """

    model_config = ConfigDict(frozen=True)

    base_url: str
    key: str | None = None
    jwt_token: str = ""
    refresh_token: str | None = None
    timestamp: float = 0.0
    expires_at: float | None = None


CLI_TOKEN_FRESHNESS_BUFFER_SECONDS: Final = 360


def get_cli_token_file_path() -> str:
    """Get the path to the CLI token file"""
    home_dir: Final = Path.home()
    config_dir: Final = home_dir / ".litellm"
    return str(config_dir / "token.json")


def cli_token_lock() -> FileLock:
    """Lock metadata and keychain operations beside the directory so read-only stores still allow logout."""
    directory: Final = Path(get_cli_token_file_path()).parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    path: Final = directory.with_name(f"{directory.name}-token.lock")
    return FileLock(str(path), timeout=60, mode=0o600, is_singleton=True)


def load_cli_token(*, vault: SecretVault = SYSTEM_KEYRING) -> CliTokenRecord | None:
    """Load a stored CLI credential, or None when it cannot be loaded."""
    outcome: Final = read_cli_token(vault=vault)
    return outcome if isinstance(outcome, CliTokenRecord) else None


def read_cli_token(*, vault: SecretVault = SYSTEM_KEYRING) -> CliTokenRecord | CredentialNotLoaded | None:
    if not Path(get_cli_token_file_path()).exists():
        return None
    try:
        with cli_token_lock():
            return _load_cli_token(vault)
    except Timeout:
        return CredentialNotLoaded(
            "CLI credential store is busy. Retry this command after the other credential operation finishes. "
            "This command did not change your stored login."
        )
    except OSError:
        return CredentialNotLoaded(
            "Could not lock the CLI credential store. Retry this command after checking the lock file permissions. "
            "This command did not change your stored login."
        )


def _load_cli_token(vault: SecretVault) -> CliTokenRecord | None:
    record: Final = _read_token_file()
    if record is None:
        return None
    return _resolve_secret(record, vault)


def save_cli_token(record: CliTokenRecord, *, vault: SecretVault = SYSTEM_KEYRING, renewal: bool = False) -> SecretSave:
    """`renewal` marks a record that continues the stored login, which the keychain may stage."""
    try:
        with cli_token_lock():
            return _save_cli_token(record, vault, renewal)
    except (OSError, Timeout) as error:
        return CredentialNotSaved(str(error))


def _save_cli_token(record: CliTokenRecord, vault: SecretVault, renewal: bool) -> SecretSave:
    """Store a freshly minted credential. Reports where its secret material ended up, and why.

    The token file is what makes a keychain-backed credential findable again, and it is also the
    half that a read-only or full directory refuses, so it is staged before the keychain is handed
    anything. A save that cannot land then leaves both stores exactly as it found them, which
    matters most when the login it failed to replace is still perfectly good.

    Staging can still succeed and the replacement fail afterwards. That is the one case where the
    keychain has already taken the new secret, and it reports itself as such rather than claiming
    the previous login survived.
    """
    replaced: Final = _read_token_file()
    stamped: Final = _stamped_past_every_stored_login(record, vault)
    staged: Final = _stage_token_file(_without_secret(stamped))
    if isinstance(staged, CredentialNotSaved):
        return staged
    outcome: Final = (
        vault.write(_encode_secret(stamped), renewal=renewal) if _holds_a_secret(stamped) else SecretStored()
    )
    if isinstance(outcome, SecretStored):
        return outcome if _commit_token_file(staged) else CredentialNotRecorded()
    discard_staged_json(staged)
    kept: Final = _keep_the_secret_in_the_file(stamped, outcome)
    if not isinstance(kept, CredentialNotSaved):
        _note_the_login_left_in_the_keychain(replaced)
    return kept


def _note_the_login_left_in_the_keychain(replaced: CliTokenRecord | None) -> None:
    """Keep the login a save could not take out of the keychain revocable once the keychain answers.

    Its token file record is about to be overwritten by one that holds its own secret, so the note
    is the only record left of the login whose refresh token the keychain still holds.
    """
    if replaced is None or _holds_a_secret(replaced):
        return
    with suppress(OSError):
        _write_keychain_not_cleared_note(_keychain_not_cleared_note_path(), replaced)


def _stamped_past_every_stored_login(record: CliTokenRecord, vault: SecretVault) -> CliTokenRecord:
    """Keep a sign-in's stamp ahead of every login already stored, whatever the clock did in between.

    The stamp is what decides a keychain secret against one still on disk, so a clock that stepped
    backwards between two logins would hand the older of them the win and put a superseded
    credential back in use. Pinning the new stamp just past the highest one either store holds costs
    one read each and changes nothing on a clock that only moves forwards.
    """
    highest: Final = _highest_stamp_already_stored(record.base_url, vault)
    if highest < record.timestamp:
        return record
    return record.model_copy(update=MappingProxyType({"timestamp": math.nextafter(highest, math.inf)}))


def _highest_stamp_already_stored(base_url: str, vault: SecretVault) -> float:
    """When the latest login either store still holds was made, or minus infinity when neither has one.

    Both are asked because the file names the login being replaced only while the two agree. A login
    the keychain took but the file could not record afterwards leaves the keychain holding the later
    of the two, and reading only the file would stamp the next sign-in below it.
    """
    previous: Final = _read_token_file()
    secret: Final = _stored_secret(base_url, vault)
    return max(
        -math.inf if previous is None else previous.timestamp,
        -math.inf if secret is None else secret.timestamp,
    )


def _stored_secret(base_url: str, vault: SecretVault) -> CliTokenSecret | None:
    """The keychain's secret for this server, when it holds one this login may be compared against"""
    match vault.read():
        case SecretFound(blob=blob):
            return _decode_secret(blob, base_url)
        case SecretMissing() | KeyringNotInstalled() | KeyringDisabled() | KeyringUnreachable():
            return None


def _keep_the_secret_in_the_file(record: CliTokenRecord, outcome: SecretWrite) -> SecretSave:
    """Fall back to the owner-only file, which is all that is left when no keychain took the secret"""
    try:
        _write_token_file(record)
    except OSError as error:
        return CredentialNotSaved(str(error))
    return outcome


def clear_cli_token(*, vault: SecretVault = SYSTEM_KEYRING) -> SecretClear:
    try:
        with cli_token_lock():
            return _clear_cli_token(vault)
    except (OSError, Timeout) as error:
        return CredentialNotCleared(str(error))


def _clear_cli_token(vault: SecretVault) -> SecretClear:
    """Remove the credential from both stores. Reports whether the keychain is now free of it.

    The token file goes whatever the keychain answers, so nothing left on disk reads as a login. A
    keychain that could not be checked, or that would not give up its entry, may still hold a
    credential of ours, so a logout that had something to end leaves a note beside the file, and the
    next logout warns again instead of reading the missing file as a clean keychain. Only a keychain
    that confirms the erase takes the note away. A file that will not go has its secret taken out
    where it lies instead.
    """
    outcome: Final = vault.erase()
    record: Final = _read_token_file()
    settled: Final = _nothing_left_behind(outcome, record)
    left_on_disk: Final = _end_the_local_login(outcome, record)
    if left_on_disk is not None:
        return left_on_disk
    return SecretErased() if settled else outcome


def _end_the_local_login(
    outcome: SecretErase, record: CliTokenRecord | None
) -> CredentialNotCleared | LoginRecordNotMoved | None:
    if _names_a_login_the_keychain_kept(outcome, record):
        return _move_token_file_to_note()
    left_on_disk: Final = _remove_token_file_or_its_secret(record)
    _note_what_the_keychain_answered(outcome, record)
    return left_on_disk


def _names_a_login_the_keychain_kept(outcome: SecretErase, record: CliTokenRecord | None) -> bool:
    match outcome:
        case KeyringDisabled() | KeyringNotInstalled() | KeyringUnreachable():
            return record is not None and not _holds_a_secret(record)
        case SecretErased() | SecretStranded():
            return False


def _move_token_file_to_note() -> LoginRecordNotMoved | None:
    """Turn the token file of a login the keychain could not be asked to end into the note that ends it later.

    The file holds no secret, so it is already the record a later logout or login pairs with the
    keychain entry to revoke the login, and renaming it needs no free space on a full disk. The file
    never stays behind as a login that signs the user back in once the keychain unlocks: a note path
    that will not take it leaves the file where it is, and the logout says so.
    """
    try:
        os.replace(get_cli_token_file_path(), _keychain_not_cleared_note_path())
    except OSError as error:
        return LoginRecordNotMoved(str(error))
    return None


def _remove_token_file_or_its_secret(record: CliTokenRecord | None) -> CredentialNotCleared | None:
    removal: Final = _remove_token_file()
    if removal is None or record is None or _scrub_file_secret(record):
        return None
    return removal


def _remove_token_file() -> CredentialNotCleared | None:
    try:
        Path(get_cli_token_file_path()).unlink(missing_ok=True)
    except OSError as error:
        return CredentialNotCleared(str(error))
    return None


def _keychain_not_cleared_note_path() -> Path:
    return Path(get_cli_token_file_path()).with_name("keychain_not_cleared")


def load_cli_token_left_in_keychain(*, vault: SecretVault = SYSTEM_KEYRING) -> CliTokenRecord | None:
    """The login an earlier logout could not erase from the keychain, once the keychain answers again.

    The token file went with that logout, so its note is the only record of the login, and the
    refresh token that revokes it is only in the keychain. A keychain entry from any other sign-in
    is never paired with the note, since the endpoints it names belong to that one login.
    """
    note: Final = _read_keychain_not_cleared_note()
    if note is None:
        return None
    secret: Final = _stored_secret(note.base_url, vault)
    if secret is None or secret.timestamp != note.timestamp:
        return None
    return note.model_copy(
        update=MappingProxyType(
            {"key": secret.key, "jwt_token": secret.jwt_token, "refresh_token": secret.refresh_token}
        )
    )


def _holds_the_noted_login(blob: str) -> bool:
    """Whether the keychain entry is the login an earlier logout could not end, which only it can revoke"""
    note: Final = _read_keychain_not_cleared_note()
    if note is None:
        return False
    secret: Final = _decode_secret(blob, note.base_url)
    return secret is not None and secret.timestamp == note.timestamp


def _read_keychain_not_cleared_note() -> CliTokenRecord | None:
    try:
        return CliTokenRecord.model_validate_json(_keychain_not_cleared_note_path().read_bytes())
    except (OSError, ValidationError):
        return None


def _note_what_the_keychain_answered(outcome: SecretErase, record: CliTokenRecord | None) -> None:
    """Keep the note that a logout left the keychain uncleared for exactly as long as that is true.

    A keychain that would not give up its entry had already handed this logout the refresh token,
    so its note holds nothing to revoke again. A login that kept its secret in the file never
    reached the keychain, so the note an earlier logout left still names the login the keychain
    holds and stays, and a logout with no file to end keeps it too.

    The secret is off disk by the time this runs, so a note that will not be written or removed is
    no reason to fail the logout. The warning printed now is then the only one the user gets.
    """
    note: Final = _keychain_not_cleared_note_path()
    with suppress(OSError):
        match outcome:
            case SecretErased():
                note.unlink(missing_ok=True)
            case SecretStranded():
                _write_keychain_not_cleared_note(note, None)
            case KeyringDisabled() | KeyringNotInstalled() | KeyringUnreachable():
                if record is not None and not note.exists():
                    _write_keychain_not_cleared_note(note, None)


def _write_keychain_not_cleared_note(note: Path, record: CliTokenRecord | None) -> None:
    """Record the login a later command can still revoke, or only that the keychain was left uncleared"""
    ensure_private_dir(note.parent)
    if record is None:
        write_private_bytes(str(note), b"")
        return
    write_private_json(str(note), _without_secret(record).model_dump(exclude_none=True))


def _nothing_left_behind(outcome: SecretErase, record: CliTokenRecord | None) -> bool:
    """Whether the keychain can be trusted to hold no credential of ours once the file is gone.

    A keychain that could not be reached is trusted only on a machine with nothing to end: no token
    file, and no note from an earlier logout that left the keychain uncleared. Even a file holding
    its own secret says only that the login which wrote it had no keychain to write to, and the
    login before it may well have had one: the entry that login left outlives both the uninstalled
    package and the file that replaced it. `SecretStranded` is the keychain answering for itself and
    outranks the file.
    """
    match outcome:
        case SecretErased():
            return True
        case SecretStranded():
            return False
        case KeyringDisabled() | KeyringNotInstalled() | KeyringUnreachable():
            return record is None and not os.path.exists(_keychain_not_cleared_note_path())


def get_litellm_gateway_api_key(
    expected_base_url: str | None = None,
    *,
    vault: SecretVault = SYSTEM_KEYRING,
) -> str | None:
    """
    Get the stored CLI API key for use with LiteLLM SDK.

    This function reads the credential created by `lite login`
    and returns the API key for use in Python scripts.

    Args:
        expected_base_url: When provided, the key is only returned if it was
            originally issued for this URL. Pass the target server URL to
            prevent credential leakage when the client is pointed at a
            different (possibly malicious) server.
        vault: Where the secret material is stored. Defaults to the OS keychain.

    Returns:
        str: The API key if found (and origin matches), None otherwise

    Example:
        >>> import litellm
        >>> api_key = litellm.get_litellm_gateway_api_key()
        >>> if api_key:
        >>>     response = litellm.completion(
        >>>         model="gpt-3.5-turbo",
        >>>         messages=[{"role": "user", "content": "Hello"}],
        >>>         api_key=api_key,
        >>>         base_url="https://your-proxy.com/v1"
        >>>     )
    """
    try:
        with cli_token_lock():
            record: Final = _read_token_file()
            if record is None:
                return None
            if expected_base_url is not None and record.base_url != expected_base_url.rstrip("/"):
                return None
            resolved: Final = _resolve_secret(record, vault)
            return None if resolved is None else resolved.key
    except (OSError, Timeout):
        return None


def is_cli_token_fresh(
    token_data: CliTokenRecord | Mapping[str, object],
    buffer_hours: float = CLI_TOKEN_FRESHNESS_BUFFER_SECONDS / 3600,
) -> bool:
    """Check whether a cached CLI token is still within its expiration window.
    Used by `lite auth print-token` to skip asking the proxy while the cached token
    is younger than `LITELLM_CLI_JWT_EXPIRATION_HOURS`. A `--pkce` credential
    carries its own `expires_at`, which is authoritative when present."""
    from litellm.constants import CLI_JWT_EXPIRATION_HOURS

    expires_at: Final = (
        token_data.expires_at if isinstance(token_data, CliTokenRecord) else token_data.get("expires_at")
    )
    if isinstance(expires_at, (int, float)):
        return time.time() < expires_at - buffer_hours * 3600
    timestamp: Final = token_data.timestamp if isinstance(token_data, CliTokenRecord) else token_data.get("timestamp")
    if not isinstance(timestamp, (int, float)):
        return False
    age_hours: Final = (time.time() - timestamp) / 3600
    return age_hours < (CLI_JWT_EXPIRATION_HOURS - buffer_hours)


def _read_token_file() -> CliTokenRecord | None:
    try:
        raw: Final = Path(get_cli_token_file_path()).read_text()
    except (OSError, ValueError):
        return None
    try:
        return CliTokenRecord.model_validate_json(raw)
    except ValidationError:
        return None


def _resolve_secret(record: CliTokenRecord, vault: SecretVault) -> CliTokenRecord | None:
    match vault.read():
        case SecretFound(blob=blob, staged=staged):
            return _apply_vault_secret(record, blob, vault, staged=staged)
        case SecretMissing():
            return _migrate_file_secret(record, vault)
        case KeyringNotInstalled() | KeyringDisabled() | KeyringUnreachable():
            return record


def _apply_vault_secret(
    record: CliTokenRecord, blob: str, vault: SecretVault, *, staged: bool = False
) -> CliTokenRecord | None:
    """Resolve the credential when both stores hold one.

    The sign-in each secret came from decides it, because either store can be the stale one. A
    secret is usually left on disk by a keychain that would not take it, which makes the file the
    fresher of the two. It is the older one when a login the keychain did take could not replace
    the file afterwards, and serving that one would put a superseded credential back in use. Equal
    stamps are one login sitting in both stores, left by a migration whose scrub was refused or by
    an upgrade that took the key into the keychain and left the refresh token behind, so that branch
    rejoins the halves and retries the migration rather than trading one credential for another.

    A scrub the file refuses leaves that superseded secret where it lies, which is the state the
    login already named when it could not replace the file, and which `lite logout` reports rather
    than counting as a clean sweep. Rolling the vault back the way a migration does is not the
    answer here, because the two stores hold different credentials and the rollback would hand the
    superseded one back out.

    A keychain entry an earlier logout could not end is left alone whatever the stamps say. Its note
    pairs only with that entry, so the next login or logout can still revoke it, while serving it
    would sign an ended login back in and moving the file's secret over it would leave its refresh
    token live with nothing on this machine able to revoke it.
    """
    if _holds_a_secret(record) and _holds_the_noted_login(blob):
        return record
    secret: Final = _decode_secret(blob, record.base_url)
    if secret is None or (_holds_a_secret(record) and secret.timestamp <= record.timestamp):
        return _migrate_file_secret(_rejoined(record, secret), vault, replacing=secret)
    _scrub_file_secret(record)
    resolved: Final = record.model_copy(
        update=MappingProxyType(
            {
                "key": secret.key,
                "jwt_token": secret.jwt_token,
                "refresh_token": secret.refresh_token,
                "timestamp": max(secret.timestamp, record.timestamp),
                "expires_at": _expiry_of_the_later_login(record, secret),
            }
        )
    )
    if staged and secret.timestamp > record.timestamp:
        _record_the_recovered_renewal(resolved, blob, vault)
    return resolved


def _record_the_recovered_renewal(resolved: CliTokenRecord, blob: str, vault: SecretVault) -> None:
    """Finish a renewal the keychain recovered from its staged copy, in both stores.

    The secret goes back into the live entry, since a `lite logout` from a version before staging deletes
    only that entry and would leave the staged copy behind. The token file takes the renewal's stamp, since
    a stopped renewal never rewrote it, and a logout that cannot reach the keychain turns the file into the
    note that pairs with the keychain entry by that stamp. The file is only updated once the live entry holds
    the secret, since the stamp is what tells the next read the recovery is still unfinished.
    """
    vault.write(blob, renewal=True)
    if vault.read() != SecretFound(blob):
        return
    staged_file: Final = _stage_token_file(_without_secret(resolved))
    if isinstance(staged_file, CredentialNotSaved):
        return
    if not _commit_token_file(staged_file):
        discard_staged_json(staged_file)


def _expiry_of_the_later_login(record: CliTokenRecord, secret: CliTokenSecret) -> float | None:
    if secret.timestamp > record.timestamp and secret.expires_at is not None:
        return secret.expires_at
    return record.expires_at


def _rejoined(record: CliTokenRecord, secret: CliTokenSecret | None) -> CliTokenRecord:
    """Put one sign-in's secret material back together when each store holds part of it.

    Upgrading from the release that kept only the key in the keychain leaves the refresh token
    behind in the file, so a single login sits across both stores. Filling in whatever the file is
    missing before the migration writes its entry is what stops that write from replacing a live key
    with nothing. Only a matching stamp is one login. Two stamps are two logins, and pairing one's
    key with the other's refresh token would build a credential neither store ever held.
    """
    if secret is None or secret.timestamp != record.timestamp:
        return record
    return record.model_copy(
        update=MappingProxyType(
            {
                "key": record.key if record.key is not None else secret.key,
                "jwt_token": record.jwt_token or secret.jwt_token,
                "refresh_token": record.refresh_token if record.refresh_token is not None else secret.refresh_token,
            }
        )
    )


def _migrate_file_secret(
    record: CliTokenRecord, vault: SecretVault, *, replacing: CliTokenSecret | None = None
) -> CliTokenRecord | None:
    """Move a file-held secret into the vault, but only once the file's copy can be taken away.

    The scrubbed file is staged first so a directory that will not accept it stops the migration
    before the keychain is handed anything. Copying the credential into a second store and only
    then discovering the first one cannot be cleaned would widen exposure instead of narrowing it,
    which is the opposite of what moving it into the keychain is for.

    A staged file that will not go into place is overwritten where it lies before the keychain is
    asked to take the new entry back, so the migration finishes on a directory that would only ever
    have refused it. Rolling back is the last resort, and a rollback the keychain also refuses
    leaves the secret in both stores until the next read, which retries this same migration.

    Only an entry this migration put there is taken back. `replacing` names one that was already in
    the keychain, whose material the new entry carries forward, so erasing it would take away the
    half the file never had, and a machine that refuses the scrub is exactly the one with nowhere
    else to keep it. The next read finds the same two halves and tries the move again.
    """
    if not _holds_a_secret(record):
        return None
    staged: Final = _stage_scrubbed_file(record)
    if staged is None:
        return record
    if not isinstance(vault.write(_encode_secret(record)), SecretStored):
        discard_staged_json(staged)
        return record
    if not _commit_token_file(staged) and not _overwrite_file_secret(record) and replacing is None:
        vault.erase()
    return record


def _scrub_file_secret(record: CliTokenRecord) -> bool:
    """Leave no secret material in the token file once the vault holds it"""
    if not _holds_a_secret(record):
        return True
    staged: Final = _stage_scrubbed_file(record)
    if staged is not None and _commit_token_file(staged):
        return True
    return _overwrite_file_secret(record)


def _overwrite_file_secret(record: CliTokenRecord) -> bool:
    """Take the secret out of the token file where it lies, when no replacement can be put in place.

    The atomic rewrite wants room for a second file and a directory that will accept it. A full disk
    refuses the first and a read-only `~/.litellm` the second, and neither stands in the way of
    shortening the file that is already there. It is worth the loss of atomicity because a partial
    write reads as no login at all, which is where the refused rewrite left the next run anyway.
    """
    try:
        overwrite_private_json(get_cli_token_file_path(), _without_secret(record).model_dump(exclude_none=True))
    except OSError:
        return False
    return True


def _stage_scrubbed_file(record: CliTokenRecord) -> str | None:
    staged: Final = _stage_token_file(_without_secret(record))
    return None if isinstance(staged, CredentialNotSaved) else staged


def _stage_token_file(record: CliTokenRecord) -> str | CredentialNotSaved:
    path: Final = Path(get_cli_token_file_path())
    try:
        ensure_private_dir(path.parent)
        return stage_private_json(str(path), record.model_dump(exclude_none=True))
    except OSError as error:
        return CredentialNotSaved(str(error))


def _commit_token_file(staged: str) -> bool:
    try:
        commit_staged_json(staged, get_cli_token_file_path())
    except OSError:
        return False
    return True


def _holds_a_secret(record: CliTokenRecord) -> bool:
    """Whether the record carries anything that would sign someone in as this user"""
    return record.key is not None or bool(record.jwt_token) or record.refresh_token is not None


def _without_secret(record: CliTokenRecord) -> CliTokenRecord:
    return record.model_copy(update=MappingProxyType({"key": None, "jwt_token": "", "refresh_token": None}))


def _encode_secret(record: CliTokenRecord) -> str:
    return CliTokenSecret(
        base_url=record.base_url,
        key=record.key,
        jwt_token=record.jwt_token,
        refresh_token=record.refresh_token,
        timestamp=record.timestamp,
        expires_at=record.expires_at,
    ).model_dump_json()


def _decode_secret(blob: str, base_url: str) -> CliTokenSecret | None:
    """The keychain entry, when it is one this metadata file may be paired with"""
    try:
        secret: Final = CliTokenSecret.model_validate_json(blob)
    except ValidationError:
        return None
    return secret if secret.base_url == base_url else None


def _write_token_file(record: CliTokenRecord) -> None:
    path: Final = Path(get_cli_token_file_path())
    ensure_private_dir(path.parent)
    write_private_json(str(path), record.model_dump(exclude_none=True))
