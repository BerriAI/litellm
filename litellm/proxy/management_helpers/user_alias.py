import inspect
import itertools
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal, Protocol, overload

from fastapi import HTTPException

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.proxy.auth.auth_checks import escape_ilike
from litellm.repositories.user_repository import UserRepository

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.utils import PrismaClient

USER_ALIAS_PATTERN: Final = re.compile(r"^[A-Za-z0-9.]+$")
USER_ALIAS_FORMAT_ERROR: Final = "user_alias may only contain letters, numbers, and dots ([A-Za-z0-9.])"

USER_ALIAS_ADVISORY_LOCK_SQL: Final = (
    "SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtext('litellm.user_alias'), hashtext($1))"
)
_FIND_USERS_BY_ALIAS_SQL: Final = (
    'SELECT "user_id", "user_alias" FROM "LiteLLM_UserTable" '
    'WHERE "user_alias" IS NOT NULL AND LOWER("user_alias") = LOWER($1) '
    "LIMIT $2"
)
_FIND_DUPLICATE_ALIAS_SQL: Final = (
    'SELECT "user_id", "user_alias" FROM "LiteLLM_UserTable" '
    'WHERE "user_alias" IS NOT NULL AND LOWER("user_alias") = LOWER($1) '
    "LIMIT 1"
)
_FIND_DUPLICATE_ALIAS_EXCLUDING_SQL: Final = (
    'SELECT "user_id", "user_alias" FROM "LiteLLM_UserTable" '
    'WHERE "user_alias" IS NOT NULL AND LOWER("user_alias") = LOWER($1) AND "user_id" <> $2 '
    "LIMIT 1"
)
_FIND_ALIASES_WITH_PREFIX_SQL: Final = (
    'SELECT "user_id", "user_alias" FROM "LiteLLM_UserTable" '
    'WHERE "user_alias" IS NOT NULL AND LOWER("user_alias") LIKE $1'
)
_FIND_EXISTING_ALIASES_BATCH_SQL: Final = (
    'SELECT "user_alias" FROM "LiteLLM_UserTable" '
    'WHERE "user_alias" IS NOT NULL AND LOWER("user_alias") = ANY($1::text[])'
)


class _RawQueryRunner(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class _UserAliasTxTable(Protocol):
    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> "LiteLLM_UserTable": ...
    async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...


def supports_async_query_raw(db: object) -> bool:
    query_raw: Final = getattr(db, "query_raw", None)
    return callable(query_raw) and inspect.iscoroutinefunction(query_raw)


def _as_raw_query_runner(db: object) -> _RawQueryRunner | None:
    if not supports_async_query_raw(db):
        return None
    return require_attributes(db, _RawQueryRunner, "query_raw")


def supports_prisma_tx(prisma_client: object) -> bool:
    tx_fn: Final = getattr(prisma_client, "tx", None)
    if not callable(tx_fn):
        return False
    db: Final = getattr(prisma_client, "db", None)
    return supports_async_query_raw(db)


def normalize_user_alias(value: str | None) -> str | None:
    if value is None:
        return None
    stripped: Final = value.strip()
    return stripped or None


def user_alias_validation_error(value: str | None) -> str | None:
    normalized: Final = normalize_user_alias(value)
    if normalized is None:
        return None
    if USER_ALIAS_PATTERN.fullmatch(normalized) is None:
        return USER_ALIAS_FORMAT_ERROR
    return None


def validate_user_alias(value: str | None) -> str | None:
    normalized: Final = normalize_user_alias(value)
    if normalized is None:
        return None
    error: Final = user_alias_validation_error(normalized)
    if error is not None:
        raise HTTPException(status_code=400, detail={"error": error})
    return normalized


def sanitize_idp_user_alias(raw: str | None) -> str | None:
    if raw is None:
        return None
    stripped: Final = raw.strip()
    if not stripped:
        return None
    dotted: Final = re.sub(r"\s+", ".", stripped)
    cleaned: Final = re.sub(r"[^A-Za-z0-9.]+", "", dotted)
    collapsed: Final = re.sub(r"\.{2,}", ".", cleaned).strip(".").lower()
    return collapsed or None


def user_alias_lock_key(alias: str) -> str:
    """Map an alias and its numeric suffixes (e.g. alice, alice1) to one advisory-lock key."""
    folded: Final = alias.strip().casefold()
    base: Final = re.sub(r"\d+$", "", folded)
    return base or folded


async def lock_user_aliases_in_tx(tx: object, aliases: Iterable[str | None]) -> None:
    """Acquire transaction-scoped advisory locks for aliases in sorted order to prevent deadlocks."""
    runner: Final = _as_raw_query_runner(tx)
    if runner is None:
        return
    keys: Final = sorted({user_alias_lock_key(alias) for alias in aliases if alias and alias.strip()})
    for key in keys:
        await runner.query_raw(USER_ALIAS_ADVISORY_LOCK_SQL, key)


def next_available_user_alias(base: str, taken_aliases: Iterable[str | None]) -> str:
    taken: Final = frozenset(alias.strip().casefold() for alias in taken_aliases if alias and alias.strip())
    if base.casefold() not in taken:
        return base
    return next(candidate for suffix in itertools.count(1) if (candidate := f"{base}{suffix}").casefold() not in taken)


async def find_user_ids_by_alias(
    prisma_client: "PrismaClient",
    alias: str,
    *,
    limit: int = 2,
    tx: object | None = None,
) -> tuple[str, ...]:
    """Return matching user_ids using the LOWER(user_alias) index when query_raw is available."""
    runner: Final = _as_raw_query_runner(tx if tx is not None else getattr(prisma_client, "db", None))
    if runner is not None:
        rows: Final = await runner.query_raw(_FIND_USERS_BY_ALIAS_SQL, alias, limit)
        return tuple(uid for row in rows if isinstance(uid := row.get("user_id"), str) and uid)
    table: Final = (getattr(tx, "litellm_usertable", None) if tx is not None else None) or UserRepository(
        prisma_client
    ).table
    matches: Final = await table.find_many(
        where={"user_alias": {"equals": escape_ilike(alias), "mode": "insensitive"}},
        take=limit,
    )
    return tuple(
        fallback_uid
        for row in matches
        if isinstance(fallback_uid := getattr(row, "user_id", None), str) and fallback_uid
    )


async def find_existing_aliases_in_batch(
    prisma_client: "PrismaClient",
    aliases: Sequence[str],
    *,
    tx: object | None = None,
) -> frozenset[str]:
    """Return lowercased aliases that already exist using the LOWER(user_alias) index."""
    if not aliases:
        return frozenset()
    runner: Final = _as_raw_query_runner(tx if tx is not None else getattr(prisma_client, "db", None))
    if runner is not None:
        lowered: Final = [alias.casefold() for alias in aliases]
        rows: Final = await runner.query_raw(  # bounded-ok: bulk batches bounded by MAX_BULK_USERS
            _FIND_EXISTING_ALIASES_BATCH_SQL, lowered
        )
        return frozenset(
            normalized.casefold()
            for row in rows
            if isinstance(raw := row.get("user_alias"), str) and (normalized := normalize_user_alias(raw)) is not None
        )
    table: Final = (getattr(tx, "litellm_usertable", None) if tx is not None else None) or UserRepository(
        prisma_client
    ).table
    alias_filter: Final = {
        "user_alias": {"in": list(aliases), "mode": "insensitive"}  # bounded-ok: bulk batches bounded by MAX_BULK_USERS
    }
    alias_rows: Final = await table.find_many(where=alias_filter)
    return frozenset(
        fallback_normalized.casefold()
        for row in alias_rows
        if (fallback_normalized := normalize_user_alias(getattr(row, "user_alias", None))) is not None
    )


async def check_duplicate_user_alias(
    user_alias: str | None,
    prisma_client: object | None,
    *,
    exclude_user_id: str | None = None,
    tx: object | None = None,
) -> None:
    normalized: Final = normalize_user_alias(user_alias)
    if normalized is None:
        return
    if prisma_client is None:
        raise ValueError("Database not connected")

    runner: Final = _as_raw_query_runner(tx if tx is not None else getattr(prisma_client, "db", None))
    if runner is not None:
        rows: Final = (
            await runner.query_raw(_FIND_DUPLICATE_ALIAS_EXCLUDING_SQL, normalized, exclude_user_id)
            if exclude_user_id is not None
            else await runner.query_raw(_FIND_DUPLICATE_ALIAS_SQL, normalized)
        )
        if rows:
            existing_value: Final[object] = rows[0].get("user_alias", normalized)
            raise HTTPException(
                status_code=409,
                detail={"error": f"User with alias {existing_value} already exists"},
            )
        return

    table: Final = (getattr(tx, "litellm_usertable", None) if tx is not None else None) or UserRepository(
        prisma_client
    ).table
    where_clause: Final[Mapping[str, object]] = (
        {
            "user_alias": {"equals": escape_ilike(normalized), "mode": "insensitive"},
            "user_id": {"not": exclude_user_id},
        }
        if exclude_user_id is not None
        else {
            "user_alias": {"equals": escape_ilike(normalized), "mode": "insensitive"},
        }
    )

    existing_user: Final[object] = await table.find_first(where=where_clause)
    if existing_user is not None:
        existing_value_fallback: Final[object] = getattr(existing_user, "user_alias", normalized)
        raise HTTPException(
            status_code=409,
            detail={"error": f"User with alias {existing_value_fallback} already exists"},
        )


async def allocate_unique_user_alias(
    raw_alias: str | None,
    prisma_client: "PrismaClient | None",
    *,
    exclude_user_id: str | None = None,
    tx: object | None = None,
) -> str | None:
    base: Final = sanitize_idp_user_alias(raw_alias)
    if base is None or prisma_client is None:
        return base

    runner: Final = _as_raw_query_runner(tx if tx is not None else getattr(prisma_client, "db", None))
    if runner is not None:
        rows: Final = await runner.query_raw(_FIND_ALIASES_WITH_PREFIX_SQL, f"{base}%")
        taken_raw: Final[tuple[str, ...]] = tuple(
            alias_val
            for row in rows
            if (exclude_user_id is None or row.get("user_id") != exclude_user_id)
            and isinstance(alias_val := row.get("user_alias"), str)
        )
        return next_available_user_alias(base, taken_raw)

    table: Final = (getattr(tx, "litellm_usertable", None) if tx is not None else None) or UserRepository(
        prisma_client
    ).table
    existing_rows: Final = await table.find_many(
        where={"user_alias": {"startswith": escape_ilike(base), "mode": "insensitive"}}
    )
    taken: Final = tuple(
        getattr(row, "user_alias", None)
        for row in existing_rows
        if exclude_user_id is None or getattr(row, "user_id", None) != exclude_user_id
    )
    return next_available_user_alias(base, taken)


def is_duplicate_user_alias_error(exc: BaseException) -> bool:
    """Return True when an exception represents a 409 duplicate user_alias conflict."""
    status_code: Final = getattr(exc, "status_code", None)
    if status_code != 409 and getattr(exc, "code", None) != "409":
        return False
    detail: Final = str(getattr(exc, "detail", "") or getattr(exc, "message", "") or exc)
    return "User with alias" in detail and "already exists" in detail


@overload
async def allocate_and_update_user_alias(
    prisma_client: "PrismaClient",
    raw_alias: str | None,
    *,
    user_id: str,
    update_data: Mapping[str, object],
    use_update_many: Literal[False] = False,
    update_many_where: Mapping[str, object] | None = None,
    clear_when_empty: bool = False,
) -> "tuple[str | None, LiteLLM_UserTable]": ...


@overload
async def allocate_and_update_user_alias(
    prisma_client: "PrismaClient",
    raw_alias: str | None,
    *,
    user_id: str,
    update_data: Mapping[str, object],
    use_update_many: Literal[True],
    update_many_where: Mapping[str, object] | None = None,
    clear_when_empty: bool = False,
) -> tuple[str | None, int]: ...


async def allocate_and_update_user_alias(
    prisma_client: "PrismaClient",
    raw_alias: str | None,
    *,
    user_id: str,
    update_data: Mapping[str, object],
    use_update_many: bool = False,
    update_many_where: Mapping[str, object] | None = None,
    clear_when_empty: bool = False,
) -> "tuple[str | None, LiteLLM_UserTable | int]":
    """Allocate a unique alias and persist the user update atomically under an advisory lock when tx() is available."""
    base: Final = sanitize_idp_user_alias(raw_alias)
    if base is not None and supports_prisma_tx(prisma_client):
        async with prisma_client.tx() as tx:
            await lock_user_aliases_in_tx(tx, (base,))
            allocated: Final = await allocate_unique_user_alias(
                raw_alias, prisma_client, exclude_user_id=user_id, tx=tx
            )
            payload: Final[Mapping[str, object]] = {
                **update_data,
                **({"user_alias": allocated} if (allocated is not None or clear_when_empty) else {}),
            }
            tx_table: Final = require_attributes(
                tx.litellm_usertable, _UserAliasTxTable, "update_many" if use_update_many else "update"
            )
            if use_update_many:
                where: Final[Mapping[str, object]] = update_many_where or {"user_id": user_id}
                return allocated, await tx_table.update_many(where=where, data=payload)
            return allocated, await tx_table.update(where={"user_id": user_id}, data=payload)

    allocated_fallback: Final = await allocate_unique_user_alias(raw_alias, prisma_client, exclude_user_id=user_id)
    payload_fallback: Final[Mapping[str, object]] = {
        **update_data,
        **({"user_alias": allocated_fallback} if (allocated_fallback is not None or clear_when_empty) else {}),
    }
    table: Final = require_attributes(
        UserRepository(prisma_client).table, _UserAliasTxTable, "update_many" if use_update_many else "update"
    )
    if use_update_many:
        where_fallback: Final[Mapping[str, object]] = update_many_where or {"user_id": user_id}
        return allocated_fallback, await table.update_many(where=where_fallback, data=payload_fallback)
    return allocated_fallback, await table.update(where={"user_id": user_id}, data=payload_fallback)
