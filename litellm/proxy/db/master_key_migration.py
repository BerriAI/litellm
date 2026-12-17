import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Final, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.proxy.agent_endpoints.agent_revision import (
    FIPS_REVISION_ENVELOPE_PREFIX,
    REVISION_ENVELOPE_PREFIX,
    HistoryKeyUnavailable,
    UnreadableRevision,
    decrypt_snapshot,
    encrypt_snapshot,
)
from litellm.proxy.auth.master_key_boot_check import (
    MIGRATE_FROM_MASTER_KEY_ENV_VAR,
    MIGRATE_FROM_SALT_KEY_ENV_VAR,
    SALT_KEY_ENV_VAR,
)
from litellm.proxy.common_utils.callback_utils import CALLBACK_VAR_ENCRYPTED_PREFIX
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    V2_GCM_PREFIX,
    decode_legacy_mcp_user_credential,
    decrypt_if_encrypted_with,
    encrypt_secret_map,
    encrypt_value_helper,
)
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.db.create_views import SupportsRawQueries


@dataclass(frozen=True, slots=True)
class _SecretColumn:
    table: str
    primary_key: str
    column: str
    is_json: bool = True
    only_rows_with_marked_ciphertexts: bool = False
    legacy_mcp_format: Literal["credential", "secret_map"] | None = None
    in_lock_order: bool = False


_AUTH_PROFILE_COLUMN: Final = _SecretColumn(
    "LiteLLM_MCPServerTable", "server_id", "additional_auth", in_lock_order=True
)
_CONFIG_COLUMN: Final = _SecretColumn("LiteLLM_Config", "param_name", "param_value")
_SECRET_COLUMNS: Final = (
    _SecretColumn("LiteLLM_ProxyModelTable", "model_id", "litellm_params"),
    _SecretColumn("LiteLLM_CredentialsTable", "credential_id", "credential_values"),
    _CONFIG_COLUMN,
    _SecretColumn("LiteLLM_GuardrailsTable", "guardrail_id", "litellm_params", only_rows_with_marked_ciphertexts=True),
    _SecretColumn("LiteLLM_SSOConfig", "id", "sso_settings"),
    _SecretColumn("LiteLLM_CacheConfig", "id", "cache_settings"),
    _SecretColumn("LiteLLM_ConfigOverrides", "config_type", "config_value"),
    _SecretColumn("LiteLLM_MCPServerTable", "server_id", "credentials"),
    _AUTH_PROFILE_COLUMN,
    _SecretColumn("LiteLLM_MCPServerTable", "server_id", "static_headers", legacy_mcp_format="secret_map"),
    _SecretColumn("LiteLLM_MCPServerTable", "server_id", "env_vars"),
    _SecretColumn("LiteLLM_MCPServerTable", "server_id", "env", legacy_mcp_format="secret_map"),
    _SecretColumn("LiteLLM_MCPServerOAuthClient", "server_id", "credentials"),
    _SecretColumn("LiteLLM_MCPUserCredentials", "id", "credential_b64", is_json=False, legacy_mcp_format="credential"),
    _SecretColumn("LiteLLM_UserProviderCredentials", "id", "credential_b64", is_json=False),
    _SecretColumn("LiteLLM_MCPUserEnvVars", "id", "values_b64", is_json=False),
    _SecretColumn("LiteLLM_SSOIdentityAssertion", "user_id", "assertion_b64", is_json=False),
    _SecretColumn("LiteLLM_SearchToolsTable", "search_tool_id", "litellm_params"),
    _SecretColumn("LiteLLM_TeamTable", "team_id", "metadata", only_rows_with_marked_ciphertexts=True),
    _SecretColumn("LiteLLM_VerificationToken", "token", "metadata", only_rows_with_marked_ciphertexts=True),
    _SecretColumn("LiteLLM_UserTable", "user_id", "metadata", only_rows_with_marked_ciphertexts=True),
    _SecretColumn("LiteLLM_DeletedTeamTable", "id", "metadata", only_rows_with_marked_ciphertexts=True),
    _SecretColumn("LiteLLM_DeletedVerificationToken", "id", "metadata", only_rows_with_marked_ciphertexts=True),
)

_AGENT_REVISION_TABLE: Final = "LiteLLM_AgentRevision"
_AGENT_REVISION_COLUMN: Final = "config"
AGENT_REVISION_ROTATION_MAX_ROWS: Final = 500
AGENT_REVISION_ROTATION_MAX_BYTES: Final = 8 * 1024 * 1024
_STORED_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_PRIMARY_KEY: Final = TypeAdapter(str)
_CIPHERTEXT: Final = TypeAdapter(str)
_MCP_SECRET_MAP: Final = TypeAdapter(dict[str, str])

ReplaceCiphertext = Callable[[str], str | None]


def replace_ciphertexts(value: JsonValue, replacement_for: ReplaceCiphertext, depth: int = 0) -> tuple[JsonValue, int]:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        return value, 0
    match value:
        case str():
            marker: Final = CALLBACK_VAR_ENCRYPTED_PREFIX if value.startswith(CALLBACK_VAR_ENCRYPTED_PREFIX) else ""
            replacement: Final = replacement_for(value.removeprefix(marker))
            return (value, 0) if replacement is None else (marker + replacement, 1)
        case list():
            items: Final = tuple(replace_ciphertexts(item, replacement_for, depth + 1) for item in value)
            return [item for item, _ in items], sum(count for _, count in items)
        case dict():
            fields: Final = {key: replace_ciphertexts(item, replacement_for, depth + 1) for key, item in value.items()}
            return {key: item for key, (item, _) in fields.items()}, sum(count for _, count in fields.values())
        case _:
            return value, 0


async def count_values_encrypted_with(database: SupportsRawQueries, signing_key: str) -> int:
    def keep(value: str) -> str | None:
        return None if decrypt_if_encrypted_with(value, signing_key) is None else value

    existing: Final = await _existing_columns(database)
    secret_total: Final = sum(
        [
            sum(
                _replace_column_ciphertexts(
                    secret_column, _STORED_VALUE.validate_python(row[secret_column.column]), keep
                )[1]
                for row in await _rows_of(database, secret_column)
            )
            for secret_column in _secret_columns_from(existing)
        ]
    )
    if (_AGENT_REVISION_TABLE, _AGENT_REVISION_COLUMN) not in existing:
        return secret_total
    return secret_total + await _count_agent_revisions_encrypted_with(database, signing_key)


async def count_values_encrypted_with_or_none(
    connect: Callable[[], Awaitable[SupportsRawQueries]], signing_key: str
) -> int | None:
    try:
        return await count_values_encrypted_with(await connect(), signing_key)
    except Exception:  # noqa: BLE001  # an unreadable database must not replace the boot refusal with a traceback
        return None


def _reencrypting(from_key: str, to_key: str) -> ReplaceCiphertext:
    def reencrypted(value: str) -> str | None:
        if from_key == to_key and value.startswith(V2_GCM_PREFIX):
            return None
        plaintext: Final = decrypt_if_encrypted_with(value, from_key)
        return None if plaintext is None else _CIPHERTEXT.validate_python(encrypt_value_helper(plaintext, to_key))

    return reencrypted


async def reencrypt_stored_values(
    database: SupportsRawQueries,
    *,
    from_key: str,
    to_key: str,
    require_unchanged: bool = False,
    upgrade_legacy_mcp: bool = False,
) -> int | None:
    reencrypted: Final = _reencrypting(from_key, to_key)
    existing: Final = await _existing_columns(database)
    migrated = 0  # rebind-ok: count successful writes while stopping on the first conflict during rotation
    for secret_column in _secret_columns_from(existing):
        for row in await _rows_of(database, secret_column):
            count = await _reencrypt_row(
                database, secret_column, row, reencrypted, to_key if upgrade_legacy_mcp else None
            )
            if count is None and require_unchanged:
                return None
            migrated += count or 0
    if (_AGENT_REVISION_TABLE, _AGENT_REVISION_COLUMN) in existing:
        rotation: Final = await rotate_agent_revision_configs(database, from_key=from_key, to_key=to_key)
        if rotation.unreadable > 0:
            raise UnreadableAgentRevisionsError(rotation.unreadable)
        if rotation.conflicts > 0 and require_unchanged:
            return None
        return migrated + rotation.rotated
    return migrated


async def _has_auth_profile_column(database: SupportsRawQueries) -> bool:
    return _AUTH_PROFILE_COLUMN in await _secret_columns_in(database)


async def stored_auth_profile_sets(database: SupportsRawQueries) -> tuple[JsonValue, ...]:
    if not await _has_auth_profile_column(database):
        return ()
    return tuple(
        _STORED_VALUE.validate_python(row[_AUTH_PROFILE_COLUMN.column])
        for row in await _rows_of(database, _AUTH_PROFILE_COLUMN)
    )


@dataclass(frozen=True, slots=True)
class ProfileRotation:
    rotated: int
    conflicts: int


async def reencrypt_auth_profile_secrets(
    database: SupportsRawQueries, *, from_key: str, to_key: str
) -> ProfileRotation:
    if not await _has_auth_profile_column(database):
        return ProfileRotation(rotated=0, conflicts=0)
    reencrypted: Final = _reencrypting(from_key, to_key)
    counts: Final = tuple(
        [
            await _reencrypt_row(database, _AUTH_PROFILE_COLUMN, row, reencrypted, None)
            for row in await _rows_of(database, _AUTH_PROFILE_COLUMN)
        ]
    )
    return ProfileRotation(
        rotated=sum(count or 0 for count in counts), conflicts=sum(count is None for count in counts)
    )


@dataclass(frozen=True, slots=True)
class AgentRevisionRotation:
    rotated: int
    skipped: int
    conflicts: int
    unreadable: int

    @property
    def complete(self) -> bool:
        return self.conflicts == 0 and self.unreadable == 0


class UnreadableAgentRevisionsError(Exception):
    def __init__(self, unreadable_count: int) -> None:
        self.unreadable_count: Final = unreadable_count
        super().__init__(
            f"{unreadable_count} LiteLLM_AgentRevision row(s) could not be decrypted with either the previous "
            "or target key. Keep the previous key configured until unreadable rows are inspected and resolved."
        )


async def rotate_agent_revision_configs(
    database: SupportsRawQueries,
    *,
    from_key: str,
    to_key: str,
    max_rows: int = AGENT_REVISION_ROTATION_MAX_ROWS,
    max_bytes: int = AGENT_REVISION_ROTATION_MAX_BYTES,
) -> AgentRevisionRotation:
    if max_rows < 1 or max_bytes < 1:
        raise ValueError("max_rows and max_bytes must be positive integers.")
    if not from_key.strip() or not to_key.strip():
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    if (_AGENT_REVISION_TABLE, _AGENT_REVISION_COLUMN) not in await _existing_columns(database):
        return AgentRevisionRotation(rotated=0, skipped=0, conflicts=0, unreadable=0)
    expected_prefix: Final = FIPS_REVISION_ENVELOPE_PREFIX if fips_mode_active() else REVISION_ENVELOPE_PREFIX
    rotated = 0  # rebind-ok: accumulate rotated agent revision rows across seek-paginated batches
    skipped = 0  # rebind-ok: accumulate already-target-encrypted rows across seek-paginated batches
    conflicts = 0  # rebind-ok: accumulate per-row CAS conflicts across seek-paginated batches
    unreadable = 0  # rebind-ok: accumulate unreadable rows across seek-paginated batches
    async for batch in _iter_agent_revision_batches(database, max_rows=max_rows, max_bytes=max_bytes):
        for row in batch:
            row_id = _PRIMARY_KEY.validate_python(row["id"])
            stored = _CIPHERTEXT.validate_python(row[_AGENT_REVISION_COLUMN])
            try:
                snapshot = decrypt_snapshot(stored, signing_key=from_key)
            except (UnreadableRevision, HistoryKeyUnavailable):
                if from_key != to_key and _can_decrypt_agent_revision(stored, to_key):
                    skipped += 1
                else:
                    unreadable += 1
                continue
            if from_key == to_key and stored.startswith(expected_prefix):
                skipped += 1
                continue
            updated = await database.execute_raw(
                'UPDATE "LiteLLM_AgentRevision" SET "config" = $3 WHERE "id" = $1 AND "config" = $2',
                row_id,
                stored,
                encrypt_snapshot(snapshot, signing_key=to_key),
            )
            if updated:
                rotated += 1
            else:
                conflicts += 1
    return AgentRevisionRotation(rotated=rotated, skipped=skipped, conflicts=conflicts, unreadable=unreadable)


def _can_decrypt_agent_revision(stored: str, signing_key: str) -> bool:
    if not signing_key.strip():
        return False
    try:
        decrypt_snapshot(stored, signing_key=signing_key)
    except (UnreadableRevision, HistoryKeyUnavailable):
        return False
    return True


async def _fetch_agent_revision_batch(
    database: SupportsRawQueries, *, after_id: str | None, max_rows: int, max_bytes: int
) -> Sequence[Mapping[str, object]]:
    seek: Final = ' AND "id" > $1' if after_id is not None else ""
    limit_p, bytes_p = ("$2", "$3") if after_id is not None else ("$1", "$2")
    params: Final[tuple[object, ...]] = (max_rows, max_bytes) if after_id is None else (after_id, max_rows, max_bytes)
    return await database.query_raw(
        'WITH page AS (SELECT "id", "config", '
        'row_number() OVER (ORDER BY "id") AS rn, '
        'sum(octet_length("config")) OVER (ORDER BY "id") AS cum_bytes '
        'FROM (SELECT "id", "config" FROM "LiteLLM_AgentRevision" '
        f'WHERE "config" IS NOT NULL{seek} ORDER BY "id" LIMIT {limit_p}) AS candidate) '
        f'SELECT "id", "config" FROM page WHERE rn = 1 OR cum_bytes <= {bytes_p} ORDER BY "id"',
        *params,
    )


async def _iter_agent_revision_batches(
    database: SupportsRawQueries, *, max_rows: int, max_bytes: int
) -> AsyncIterator[Sequence[Mapping[str, object]]]:
    after_id: str | None = None  # rebind-ok: advance seek cursor to the last row id of each batch
    while True:
        batch = await _fetch_agent_revision_batch(database, after_id=after_id, max_rows=max_rows, max_bytes=max_bytes)
        if not batch:
            return
        yield batch
        after_id = _PRIMARY_KEY.validate_python(batch[-1]["id"])


async def _count_agent_revisions_encrypted_with(database: SupportsRawQueries, signing_key: str) -> int:
    if not signing_key.strip():
        return 0
    matched = 0  # rebind-ok: count matching rows across seek-paginated batches
    async for batch in _iter_agent_revision_batches(
        database, max_rows=AGENT_REVISION_ROTATION_MAX_ROWS, max_bytes=AGENT_REVISION_ROTATION_MAX_BYTES
    ):
        for row in batch:
            if _can_decrypt_agent_revision(_CIPHERTEXT.validate_python(row[_AGENT_REVISION_COLUMN]), signing_key):
                matched += 1
    return matched


async def _count_unreadable_agent_revisions(database: SupportsRawQueries, *, from_key: str, to_key: str) -> int:
    if (_AGENT_REVISION_TABLE, _AGENT_REVISION_COLUMN) not in await _existing_columns(database):
        return 0
    unreadable = 0  # rebind-ok: count unreadable rows across seek-paginated batches
    async for batch in _iter_agent_revision_batches(
        database, max_rows=AGENT_REVISION_ROTATION_MAX_ROWS, max_bytes=AGENT_REVISION_ROTATION_MAX_BYTES
    ):
        for row in batch:
            stored = _CIPHERTEXT.validate_python(row[_AGENT_REVISION_COLUMN])
            if not _can_decrypt_agent_revision(stored, from_key) and not _can_decrypt_agent_revision(stored, to_key):
                unreadable += 1
    return unreadable


async def _existing_columns(database: SupportsRawQueries) -> frozenset[tuple[str, str]]:
    return frozenset(
        (str(row["table_name"]), str(row["column_name"]))
        for row in await database.query_raw(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = ANY (current_schemas(false))"
        )
    )


def _secret_columns_from(existing: frozenset[tuple[str, str]]) -> tuple[_SecretColumn, ...]:
    return tuple(
        secret_column for secret_column in _SECRET_COLUMNS if (secret_column.table, secret_column.column) in existing
    )


async def _secret_columns_in(database: SupportsRawQueries) -> tuple[_SecretColumn, ...]:
    return _secret_columns_from(await _existing_columns(database))


async def _rows_of(database: SupportsRawQueries, secret_column: _SecretColumn) -> tuple[Mapping[str, object], ...]:
    marked_only: Final = (
        f" AND \"{secret_column.column}\"::text LIKE '%{CALLBACK_VAR_ENCRYPTED_PREFIX}%'"
        if secret_column.only_rows_with_marked_ciphertexts
        else ""
    )
    lock_order: Final = f' ORDER BY "{secret_column.primary_key}" COLLATE "C"' if secret_column.in_lock_order else ""
    return tuple(
        await database.query_raw(
            f'SELECT "{secret_column.primary_key}", "{secret_column.column}" FROM "{secret_column.table}" '
            f'WHERE "{secret_column.column}" IS NOT NULL{marked_only}{lock_order}'
        )
    )


async def _reencrypt_row(
    database: SupportsRawQueries,
    secret_column: _SecretColumn,
    row: Mapping[str, object],
    reencrypted: ReplaceCiphertext,
    legacy_mcp_key: str | None,
) -> int | None:
    stored: Final = _STORED_VALUE.validate_python(row[secret_column.column])
    migrated, count = _replace_column_ciphertexts(secret_column, stored, reencrypted, legacy_mcp_key)
    if count == 0:
        return 0
    cast_to: Final = "::jsonb" if secret_column.is_json else ""
    rows_updated: Final = await database.execute_raw(
        f'UPDATE "{secret_column.table}" SET "{secret_column.column}" = $1{cast_to} '
        f'WHERE "{secret_column.primary_key}" = $2 AND "{secret_column.column}" = $3{cast_to}',
        _as_sql_parameter(migrated, secret_column),
        _PRIMARY_KEY.validate_python(row[secret_column.primary_key]),
        _as_sql_parameter(stored, secret_column),
    )
    return count if rows_updated else None


def _encrypt_legacy_mcp_map(stored: JsonValue, to_key: str) -> str | None:
    if not (isinstance(stored, dict) or (isinstance(stored, str) and stored.lstrip().startswith("{"))):
        return None
    try:
        plaintext: Final = (
            _MCP_SECRET_MAP.validate_json(stored, strict=True)
            if isinstance(stored, str)
            else _MCP_SECRET_MAP.validate_python(stored, strict=True)
        )
    except ValidationError:
        return None
    return encrypt_secret_map(plaintext, new_encryption_key=to_key) if plaintext else None


def _replace_column_ciphertexts(
    column: _SecretColumn, stored: JsonValue, replacement_for: ReplaceCiphertext, legacy_mcp_key: str | None = None
) -> tuple[JsonValue, int]:
    if legacy_mcp_key is not None and column.legacy_mcp_format == "secret_map":
        encrypted_map: Final = _encrypt_legacy_mcp_map(stored, legacy_mcp_key)
        if encrypted_map is not None:
            return encrypted_map, 1
    if column.is_json and isinstance(stored, str) and stored.lstrip().startswith(("{", "[", '"')):
        try:
            parsed: Final = _STORED_VALUE.validate_json(stored)
        except ValueError:
            return stored, 0
        replaced, count = replace_ciphertexts(parsed, replacement_for)
        return (json.dumps(replaced), count) if count else (stored, 0)
    migrated, migrated_count = replace_ciphertexts(stored, replacement_for)
    if migrated_count or legacy_mcp_key is None:
        return migrated, migrated_count
    if column.legacy_mcp_format == "credential" and isinstance(stored, str) and not stored.startswith(V2_GCM_PREFIX):
        plaintext: Final = decode_legacy_mcp_user_credential(stored)
        if plaintext is not None:
            return encrypt_value_helper(plaintext, legacy_mcp_key), 1
    return stored, 0


def _as_sql_parameter(value: JsonValue, secret_column: _SecretColumn) -> str:
    return json.dumps(value) if secret_column.is_json else _CIPHERTEXT.validate_python(value)


class NothingToMigrate(Enum):
    SALT_KEY_ENCRYPTS_STORED_VALUES = "salt_key_encrypts_stored_values"
    NO_DATABASE = "no_database"
    NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY = "nothing_encrypted_with_previous_key"


@dataclass(frozen=True, slots=True)
class Migrated:
    migrated: int
    remaining: int


@dataclass(frozen=True, slots=True)
class MigrationFailed:
    error: Exception


MigrationOutcome = NothingToMigrate | Migrated | MigrationFailed


async def migrate_if_requested(
    *,
    environ: Mapping[str, str],
    master_key: str | None,
    connected_database: Callable[[], SupportsRawQueries | None],
    log: Callable[[str], None],
    raise_unless_tolerated: Callable[[Exception], None],
) -> MigrationOutcome | None:
    previous_master_key: Final = environ.get(MIGRATE_FROM_MASTER_KEY_ENV_VAR)
    if previous_master_key is None or master_key is None:
        return None
    outcome: Final = await migrate_from_previous_master_key(
        previous_master_key=previous_master_key,
        master_key=master_key,
        salt_key_is_set=SALT_KEY_ENV_VAR in environ,
        database=connected_database(),
        log=log,
    )
    if isinstance(outcome, MigrationFailed):
        raise_unless_tolerated(outcome.error)
    return outcome


async def migrate_from_salt_key_if_requested(
    *,
    environ: Mapping[str, str],
    master_key: str | None,
    connected_database: Callable[[], SupportsRawQueries | None],
    log: Callable[[str], None],
    raise_unless_tolerated: Callable[[Exception], None],
) -> MigrationOutcome | None:
    """Moves stored values from the LITELLM_MIGRATE_FROM_SALT_KEY key to the key get_salt_key() encrypts with."""
    previous_salt_key: Final = environ.get(MIGRATE_FROM_SALT_KEY_ENV_VAR)
    encryption_key: Final = environ.get(SALT_KEY_ENV_VAR, master_key)
    if previous_salt_key is None or encryption_key is None:
        return None
    outcome: Final = await _migrate_and_log(
        _KeyChange(
            from_key=previous_salt_key,
            to_key=encryption_key,
            variable=MIGRATE_FROM_SALT_KEY_ENV_VAR,
            new_key=_NEW_SALT_KEY if SALT_KEY_ENV_VAR in environ else _CURRENT_MASTER_KEY,
            refused_when_database_stores_salt_key=True,
        ),
        database=connected_database(),
        log=log,
    )
    if isinstance(outcome, MigrationFailed):
        if isinstance(outcome.error, SaltKeyStoredInDatabaseError):
            raise outcome.error
        raise_unless_tolerated(outcome.error)
    return outcome


async def migrate_from_previous_master_key(
    *,
    previous_master_key: str,
    master_key: str,
    salt_key_is_set: bool,
    database: SupportsRawQueries | None,
    log: Callable[[str], None],
) -> MigrationOutcome:
    if salt_key_is_set:
        log(describe_outcome(NothingToMigrate.SALT_KEY_ENCRYPTS_STORED_VALUES))
        return NothingToMigrate.SALT_KEY_ENCRYPTS_STORED_VALUES
    return await _migrate_and_log(
        _KeyChange(
            from_key=previous_master_key,
            to_key=master_key,
            variable=MIGRATE_FROM_MASTER_KEY_ENV_VAR,
            new_key=_NEW_MASTER_KEY,
        ),
        database=database,
        log=log,
    )


_NEW_MASTER_KEY: Final = "new master key"
_NEW_SALT_KEY: Final = "new salt key"
_CURRENT_MASTER_KEY: Final = "master key"


@dataclass(frozen=True, slots=True)
class _KeyChange:
    from_key: str = field(repr=False)
    to_key: str = field(repr=False)
    variable: str
    new_key: str
    refused_when_database_stores_salt_key: bool = False


class SaltKeyStoredInDatabaseError(Exception):
    """The stored LITELLM_SALT_KEY is applied to the process after boot, so it would replace the new salt key."""

    def __init__(self) -> None:
        super().__init__(
            f"{MIGRATE_FROM_SALT_KEY_ENV_VAR} is set, but the database's stored environment variables hold "
            f"{SALT_KEY_ENV_VAR}, which would replace the new salt key and leave every migrated value unreadable. "
            f'Nothing was migrated. Delete {SALT_KEY_ENV_VAR} from the "environment_variables" row of '
            '"LiteLLM_Config", then start the proxy again.'
        )


async def _database_stores_salt_key(database: SupportsRawQueries) -> bool:
    return any(
        row[_CONFIG_COLUMN.primary_key] == "environment_variables"
        and isinstance(stored := _STORED_VALUE.validate_python(row[_CONFIG_COLUMN.column]), dict)
        and any(name.upper() == SALT_KEY_ENV_VAR and value is not None for name, value in stored.items())
        for row in await _rows_of(database, _CONFIG_COLUMN)
    )


async def _migrate_and_log(
    change: _KeyChange, *, database: SupportsRawQueries | None, log: Callable[[str], None]
) -> MigrationOutcome:
    outcome: Final = await _migrate_or_failure(change, database=database, log=log)
    log(describe_outcome(outcome, variable=change.variable, new_key=change.new_key))
    return outcome


async def _migrate_or_failure(
    change: _KeyChange, *, database: SupportsRawQueries | None, log: Callable[[str], None]
) -> MigrationOutcome:
    try:
        return await _migrate(change, database=database, log=log)
    except Exception as error:  # noqa: BLE001  # a value, so the boot applies its own database outage rule to it
        return MigrationFailed(error=error)


async def _migrate(
    change: _KeyChange, *, database: SupportsRawQueries | None, log: Callable[[str], None]
) -> MigrationOutcome:
    if database is None:
        return NothingToMigrate.NO_DATABASE
    if change.from_key == change.to_key:
        return NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY
    if change.refused_when_database_stores_salt_key and await _database_stores_salt_key(database):
        raise SaltKeyStoredInDatabaseError
    found: Final = await count_values_encrypted_with(database, change.from_key)
    if found == 0:
        unreadable_before: Final = await _count_unreadable_agent_revisions(
            database, from_key=change.from_key, to_key=change.to_key
        )
        if unreadable_before > 0:
            raise UnreadableAgentRevisionsError(unreadable_before)
        return NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY
    log(f"Re-encrypting {found} stored value(s) from the {change.variable} key to the {change.new_key}.")
    migrated_count: Final = await reencrypt_stored_values(database, from_key=change.from_key, to_key=change.to_key) or 0
    remaining: Final = await count_values_encrypted_with(database, change.from_key)
    if remaining == 0:
        unreadable_after: Final = await _count_unreadable_agent_revisions(
            database, from_key=change.from_key, to_key=change.to_key
        )
        if unreadable_after > 0:
            raise UnreadableAgentRevisionsError(unreadable_after)
    migrated: Final = Migrated(migrated=migrated_count, remaining=remaining)
    another_worker_migrated_everything: Final = migrated == Migrated(migrated=0, remaining=0)
    return NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY if another_worker_migrated_everything else migrated


def describe_outcome(
    outcome: MigrationOutcome, *, variable: str = MIGRATE_FROM_MASTER_KEY_ENV_VAR, new_key: str = _NEW_MASTER_KEY
) -> str:
    match outcome:
        case NothingToMigrate.SALT_KEY_ENCRYPTS_STORED_VALUES:
            return (
                f"{variable} is set, but {SALT_KEY_ENV_VAR} is what encrypts your stored "
                f"values, so there is nothing to migrate. You may now delete {variable}."
            )
        case NothingToMigrate.NO_DATABASE:
            return (
                f"{variable} is set, but no database is connected, so nothing was migrated. If "
                f"this proxy has no database, you may now delete {variable}."
            )
        case NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY:
            return (
                f"{variable} is still set, but nothing in the database is left to migrate "
                f"from that key. You may now delete {variable}."
            )
        case Migrated(migrated=migrated, remaining=0):
            return (
                f"Done re-encrypting {migrated} stored value(s) with the {new_key}. You may now delete the "
                f"{variable} environment variable."
            )
        case Migrated(migrated=migrated, remaining=remaining):
            return (
                f"Re-encrypted {migrated} stored value(s), but {remaining} are still encrypted with the previous key "
                f"because they changed during the migration. Keep {variable} set and restart "
                "the proxy to migrate them."
            )
        case MigrationFailed(error=SaltKeyStoredInDatabaseError() as refusal):
            return str(refusal)
        case MigrationFailed(error=UnreadableAgentRevisionsError() as refusal):
            return str(refusal)
        case MigrationFailed(error=error):
            cause: Final = f"{type(error).__name__}: {error}"[:300]
            return (
                f"Could not migrate stored values from the {variable} key ({cause}). Values "
                "still encrypted with the previous key cannot be read until the migration succeeds. Keep "
                f"{variable} set and restart the proxy once the database is reachable."
            )
        case _:
            assert_never(outcome)
