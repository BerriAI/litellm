import itertools
import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.proxy.auth.auth_checks import escape_ilike
from litellm.repositories.user_repository import UserRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

USER_ALIAS_PATTERN: Final = re.compile(r"^[A-Za-z0-9.]+$")
USER_ALIAS_FORMAT_ERROR: Final = "user_alias may only contain letters, numbers, and dots ([A-Za-z0-9.])"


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


def next_available_user_alias(base: str, taken_aliases: Iterable[str | None]) -> str:
    taken: Final = frozenset(alias.strip().casefold() for alias in taken_aliases if alias and alias.strip())
    if base.casefold() not in taken:
        return base
    return next(candidate for suffix in itertools.count(1) if (candidate := f"{base}{suffix}").casefold() not in taken)


async def check_duplicate_user_alias(
    user_alias: str | None,
    prisma_client: "PrismaClient | None",
    *,
    exclude_user_id: str | None = None,
) -> None:
    normalized: Final = normalize_user_alias(user_alias)
    if normalized is None:
        return
    if prisma_client is None:
        raise ValueError("Database not connected")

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

    existing_user: Final[object] = await UserRepository(prisma_client).table.find_first(where=where_clause)
    if existing_user is not None:
        existing_value: Final = getattr(existing_user, "user_alias", normalized)
        raise HTTPException(
            status_code=409,
            detail={"error": f"User with alias {existing_value} already exists"},
        )


async def allocate_unique_user_alias(
    raw_alias: str | None,
    prisma_client: "PrismaClient | None",
    *,
    exclude_user_id: str | None = None,
) -> str | None:
    base: Final = sanitize_idp_user_alias(raw_alias)
    if base is None or prisma_client is None:
        return base

    existing_rows: Final = await UserRepository(prisma_client).table.find_many(
        where={"user_alias": {"startswith": escape_ilike(base), "mode": "insensitive"}}
    )
    taken: Final = tuple(
        getattr(row, "user_alias", None)
        for row in existing_rows
        if exclude_user_id is None or getattr(row, "user_id", None) != exclude_user_id
    )
    return next_available_user_alias(base, taken)
