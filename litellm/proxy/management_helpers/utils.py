# What is this?
## Helper utils for the management endpoints (keys/users/teams)
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from types import MappingProxyType
from typing import Final, NoReturn, ParamSpec, Protocol, TypeVar

from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, TypeAdapter
from starlette.exceptions import HTTPException as StarletteHTTPException
from typing_extensions import LiteralString

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.integrations.otel.model.config import is_otel_v2_enabled
from litellm.litellm_core_utils.core_helpers import (
    KeywordArguments,
    attribute_or_none,
    dict_from_pairs,
    has_attributes,
    require_attributes,
)
from litellm.litellm_core_utils.duration_parser import normalize_duration
from litellm.models.team import BudgetLimitEntry
from litellm.proxy._types import (  # key request types; user request types; team request types; customer request types
    BudgetNewRequest,
    DeleteCustomerRequest,
    DeleteTeamRequest,
    DeleteUserRequest,
    KeyRequest,
    LiteLLM_BudgetTable,
    LiteLLM_MCPServerTable,
    LiteLLM_TeamMembership,
    LiteLLM_UserTable,
    ManagementEndpointLoggingPayload,
    Member,
    RegenerateKeyRequest,
    Span,
    SSOUserDefinedValues,
    UpdateCustomerRequest,
    UpdateKeyRequest,
    UpdateTeamRequest,
    UpdateUserRequest,
    UserAPIKeyAuth,
    VirtualKeyEvent,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.timezone_utils import (
    budget_duration_error,
    get_budget_reset_time,
    get_budget_window_reset_fields,
)
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET
from litellm.proxy.utils import PrismaClient, jsonify_object
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.team_membership_repository import TeamMembershipRepository
from litellm.repositories.user_repository import UserRepository

_BUDGET_DATA_MAPPING: Final = TypeAdapter(Mapping[str, object])


class _PrismaRecord(Protocol):
    """Row surface the management helpers read back from Prisma."""

    def model_dump(self) -> Mapping[str, object]: ...


class _PrismaUserRecord(Protocol):
    """User row surface the management helpers read back from Prisma."""

    user_id: str

    def model_dump(self) -> Mapping[str, object]: ...


class _PrismaBudgetRecord(Protocol):
    """Budget row surface the management helpers read back from Prisma."""

    budget_id: str

    def model_dump(self) -> Mapping[str, object]: ...


class _PrismaBudgetTable(Protocol):
    """Budget table actions the management helpers issue."""

    async def create(self, *, data: Mapping[str, object]) -> _PrismaBudgetRecord: ...

    async def find_unique(self, *, where: Mapping[str, object]) -> _PrismaBudgetRecord | None: ...


class _PrismaUserTable(Protocol):
    """User table actions the management helpers issue."""

    async def update_many(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...

    async def upsert(
        self, *, where: Mapping[str, object], data: Mapping[str, Mapping[str, object]]
    ) -> _PrismaUserRecord | None: ...

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_PrismaUserRecord]: ...


class _PrismaTeamMembershipTable(Protocol):
    """Team membership table actions the management helpers issue."""

    async def upsert(
        self, *, where: Mapping[str, object], data: Mapping[str, Mapping[str, object]], include: Mapping[str, bool]
    ) -> _PrismaRecord: ...


class BudgetWriteTx(Protocol):
    """Where `resolve_member_budget_id` reads and writes budgets when the caller owns the transaction."""

    @property
    def litellm_budgettable(self) -> _PrismaBudgetTable: ...


class MemberWriteTx(BudgetWriteTx, Protocol):
    """Transaction surface `add_new_member` writes through when the caller owns one.

    A caller already holding a transaction, and with it a pooled connection plus that
    transaction's locks, passes it here so these writes reuse that connection rather than
    checking out another one that lock waiters may already have drained from the pool.
    """

    @property
    def litellm_usertable(self) -> _PrismaUserTable: ...

    @property
    def litellm_teammembership(self) -> _PrismaTeamMembershipTable: ...


def _user_table(prisma_client: PrismaClient, tx: MemberWriteTx | None) -> _PrismaUserTable:
    return tx.litellm_usertable if tx is not None else UserRepository(prisma_client).table


def _budget_table(prisma_client: PrismaClient, tx: BudgetWriteTx | None) -> _PrismaBudgetTable:
    return tx.litellm_budgettable if tx is not None else BudgetRepository(prisma_client).table


def reject_budget_windows(row: Mapping[str, object]) -> None:
    if row.get("budget_limits"):
        raise_budget_windows_unsupported()


def raise_budget_windows_unsupported() -> NoReturn:
    raise HTTPException(
        status_code=400,
        detail={"error": "Concurrent budget windows are currently supported only by customer hierarchies."},
    )


async def validate_scalar_budget_attachment(
    prisma_client: PrismaClient, budget_id: str | None, tx: MemberWriteTx | None = None
) -> _PrismaBudgetRecord | None:
    if budget_id is None:
        return
    table: Final = (
        tx.litellm_budgettable
        if tx is not None
        else require_attributes(
            attribute_or_none(prisma_client.writer_db, "litellm_budgettable"), _PrismaBudgetTable, "find_unique"
        )
    )
    row: Final = await table.find_unique(where={"budget_id": budget_id})
    if row is not None:
        reject_budget_windows(row.model_dump())
    return row


_UNSUPPORTED_BUDGET_REFERENCES: Final = """SELECT EXISTS (
    SELECT 1 FROM "LiteLLM_VerificationToken" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_EndUserTable" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_ProjectTable" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_TagTable" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_TeamMembership" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_OrganizationMembership" WHERE budget_id = $1
    UNION ALL SELECT 1 FROM "LiteLLM_TeamTable" WHERE metadata->>'team_member_budget_id' = $1
    UNION ALL SELECT 1 FROM "LiteLLM_VerificationToken" WHERE metadata->>'end_user_budget_id' = $1
) AS referenced"""
_BUDGET_REFERENCE_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


class _BudgetReferenceReader(Protocol):
    async def query_raw(self, query: LiteralString, *args: str) -> object: ...


async def validate_budget_windows_update(db: object, budget_id: str) -> None:
    reader: Final = require_attributes(db, _BudgetReferenceReader, "query_raw")
    rows: Final = _BUDGET_REFERENCE_ROWS.validate_python(
        await reader.query_raw(_UNSUPPORTED_BUDGET_REFERENCES, budget_id)
    )
    if litellm.max_end_user_budget_id == budget_id or any(row.get("referenced") is True for row in rows):
        raise HTTPException(
            status_code=400,
            detail={"error": "Detach non-customer-hierarchy consumers before adding concurrent budget windows."},
        )


_UNRELATED_BUDGET_REFERENCES: Final = """SELECT EXISTS (
    SELECT 1 FROM "LiteLLM_TeamTable" WHERE metadata->>'team_member_budget_id' = $1
    UNION ALL SELECT 1 FROM "LiteLLM_VerificationToken" WHERE metadata->>'end_user_budget_id' = $1
    UNION ALL SELECT 1 FROM "LiteLLM_CustomerOrganizationTable" WHERE $1 = ANY(budget_template_ids)
    UNION ALL SELECT 1 FROM "LiteLLM_Config"
        WHERE param_name LIKE '%budget_group_ids' AND jsonb_exists(
            CASE WHEN jsonb_typeof(param_value) = 'string' THEN (param_value #>> '{}')::jsonb ELSE param_value END, $1
        )
) AS referenced"""


async def budget_is_named_outside_its_relations(db: object, budget_id: str) -> bool:
    """Whether a default, a budget catalog, or an organization's templates name the budget without a foreign key."""
    reader: Final = require_attributes(db, _BudgetReferenceReader, "query_raw")
    rows: Final = _BUDGET_REFERENCE_ROWS.validate_python(
        await reader.query_raw(_UNRELATED_BUDGET_REFERENCES, budget_id)
    )
    return litellm.max_end_user_budget_id == budget_id or any(row.get("referenced") is True for row in rows)


def _team_membership_table(prisma_client: PrismaClient, tx: MemberWriteTx | None) -> _PrismaTeamMembershipTable:
    return tx.litellm_teammembership if tx is not None else TeamMembershipRepository(prisma_client).table


async def _find_users_by_email(
    prisma_client: PrismaClient, tx: MemberWriteTx | None, user_email: str
) -> Sequence[_PrismaUserRecord]:
    if tx is not None:
        return await tx.litellm_usertable.find_many(where={"user_email": user_email})
    rows: Final[Sequence[_PrismaUserRecord] | None] = await prisma_client.get_data(
        key_val={"user_email": user_email},
        table_name="user",
        query_type="find_all",
    )
    return rows if rows is not None else ()


async def _upsert_user_row(
    user_table: _PrismaUserTable, user_id: str, create_data: Mapping[str, object]
) -> _PrismaUserRecord | None:
    """Insert the user row if it is absent, leaving an existing row as it is.

    Upserting keeps concurrent provisioning of the same new user from racing on create.
    The update branch re-states user_id rather than being empty because Prisma only
    compiles an upsert down to INSERT ... ON CONFLICT when the update is non-empty, and
    otherwise falls back to a racy SELECT-then-INSERT.
    """
    return await user_table.upsert(
        where={"user_id": user_id},
        data={"create": create_data, "update": {"user_id": user_id}},
    )


async def _create_user_row(
    prisma_client: PrismaClient, tx: MemberWriteTx | None, user_data: dict[str, object]
) -> _PrismaUserRecord | None:
    if tx is not None:
        return await _upsert_user_row(tx.litellm_usertable, str(user_data["user_id"]), jsonify_object(user_data))
    return await prisma_client.insert_data(data=user_data, table_name="user")


BUDGET_WINDOWS_ADAPTER: Final = TypeAdapter(tuple[BudgetLimitEntry, ...])


def budget_windows_json(requested: Sequence[BudgetLimitEntry] | None, stored: Sequence[BudgetLimitEntry] | None) -> str:
    if not requested:
        return json.dumps(None)
    stored_windows: Final = MappingProxyType(
        {window.budget_duration: window for window in stored or () if window.reset_at is not None}
    )
    return json.dumps(
        [
            {
                **window.model_dump(exclude={"window_start", "reset_at"}),
                **_stored_or_new_window_fields(window.budget_duration, stored_windows.get(window.budget_duration)),
            }
            for window in requested
        ]
    )


@dataclass(frozen=True, slots=True)
class PlainBudget:
    """The `max_budget` and `budget_duration` pair of a key or team."""

    limit: float | None
    duration: str | None


def windows_following_budget_edit(
    data: UpdateKeyRequest | RegenerateKeyRequest | UpdateTeamRequest,
    old: PlainBudget,
    stored: Sequence[BudgetLimitEntry] | None,
) -> tuple[BudgetLimitEntry, ...] | None:
    """Windows to write when an edit names only the plain budget, None when they stay untouched."""
    if "budget_limits" in data.model_fields_set:
        return None
    return windows_following_plain_budget(
        stored,
        old=old,
        new=PlainBudget(
            limit=data.max_budget if "max_budget" in data.model_fields_set else old.limit,
            duration=old.duration
            if "budget_duration" not in data.model_fields_set or data.budget_duration == ""
            else data.budget_duration,
        ),
    )


def windows_following_plain_budget(
    stored: Sequence[BudgetLimitEntry] | None, *, old: PlainBudget, new: PlainBudget
) -> tuple[BudgetLimitEntry, ...] | None:
    """Move the one window equal to the old plain budget to the new one, None when nothing has to move.

    A removed budget removes the window. So does a new duration that another window already has, because
    durations are unique per row and the plain budget still enforces the limit.
    """
    if old.limit is None or old.duration is None:
        return None
    old_schedule: Final = normalize_duration(old.duration)
    new_schedule: Final = None if new.duration is None else normalize_duration(new.duration)
    if (new.limit, new_schedule) == (old.limit, old_schedule):
        return None
    windows: Final = tuple(stored or ())
    matches: Final = tuple(
        index
        for index, window in enumerate(windows)
        if window.max_budget == old.limit and normalize_duration(window.budget_duration) == old_schedule
    )
    if len(matches) != 1:
        return None
    before: Final = windows[: matches[0]]
    after: Final = windows[matches[0] + 1 :]
    duration: Final = windows[matches[0]].budget_duration if new_schedule == old_schedule else new.duration
    if (
        new.limit is None
        or duration is None
        or any(normalize_duration(window.budget_duration) == new_schedule for window in (*before, *after))
    ):
        return (*before, *after)
    return (*before, BudgetLimitEntry(budget_duration=duration, max_budget=new.limit), *after)


def _stored_or_new_window_fields(duration: str, stored: BudgetLimitEntry | None) -> Mapping[str, str]:
    if stored is None or stored.reset_at is None:
        return get_budget_window_reset_fields(duration)
    return MappingProxyType(
        {
            "reset_at": stored.reset_at.isoformat(),
            **({"window_start": stored.window_start.isoformat()} if stored.window_start is not None else {}),
        }
    )


def initial_budget_windows_json(raw_windows: object) -> str:
    return budget_windows_json(
        None if raw_windows is None else BUDGET_WINDOWS_ADAPTER.validate_python(raw_windows), stored=None
    )


def get_new_internal_user_defaults(user_id: str, user_email: str | None = None) -> dict[str, object]:
    user_info: Final = litellm.default_internal_user_params or {}

    returned_dict: Final[SSOUserDefinedValues] = {
        "models": user_info.get("models") or [],
        "max_budget": user_info.get("max_budget", litellm.max_internal_user_budget),
        "budget_duration": user_info.get("budget_duration", litellm.internal_user_budget_duration),
        "user_email": user_email or user_info.get("user_email", None),
        "user_id": user_id,
        "user_role": "internal_user",
    }

    non_null_dict: Final = {}
    for k, v in returned_dict.items():
        if v is not None:
            non_null_dict[k] = v
    return {
        **non_null_dict,
        **(
            {"budget_limits": initial_budget_windows_json(user_info["budget_limits"])}
            if "budget_limits" in user_info
            else {}
        ),
    }


async def handle_budget_for_entity(
    data: BaseModel | Mapping[str, object],
    existing_budget_id: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    litellm_proxy_admin_name: str,
    cleared_budget_fields: AbstractSet[str] = frozenset(),
) -> str | None:
    """
    Common helper to handle budget creation/updates for entities (organizations, tags, etc).

    This function:
    1. Creates a new budget if budget_id is None but budget fields are provided
    2. Updates an existing budget if budget fields are provided and budget_id exists
    3. Returns the budget_id to use (existing or newly created)

    Args:
        data: The request object (e.g., TagNewRequest, NewOrganizationRequest, etc.) containing budget fields
        existing_budget_id: The existing budget_id if updating an entity, None if creating new
        user_api_key_dict: User authentication info
        prisma_client: Database client
        litellm_proxy_admin_name: Admin name for audit trail

    Returns:
        Optional[str]: The budget_id to use, or None if no budget was created/updated
    """
    from litellm.proxy.management_endpoints.budget_management_endpoints import (
        update_budget,
    )

    # Get all budget field names
    budget_params: Final = LiteLLM_BudgetTable.model_fields.keys() - {"budget_id"}

    # Extract budget fields from data
    _json_data: Final = _BUDGET_DATA_MAPPING.validate_python(
        data.model_dump(exclude_none=True) if isinstance(data, BaseModel) else data
    )
    _budget_data: Final = MappingProxyType(
        {
            k: _json_data.get(k)
            for k in budget_params
            if k in _json_data or (existing_budget_id is not None and k in cleared_budget_fields)
        }
    )

    # Check if budget_id is explicitly provided in the data
    data_budget_id: Final[str | None] = getattr(data, "budget_id", None)
    await validate_scalar_budget_attachment(prisma_client, data_budget_id)

    # Case 1: Creating new entity - no existing budget_id
    if existing_budget_id is None:
        if data_budget_id is not None:
            # Use the provided budget_id
            return data_budget_id
        elif _budget_data:
            # Create a new budget with the provided fields
            budget_row: Final = LiteLLM_BudgetTable.model_validate(dict(_budget_data))
            reset: Final = (
                {"budget_reset_at": get_budget_reset_time(budget_duration=budget_row.budget_duration)}
                if budget_row.budget_duration is not None and budget_duration_error(budget_row.budget_duration) is None
                else {}
            )
            new_budget_data: Final = prisma_client.jsonify_object({**budget_row.model_dump(exclude_none=True), **reset})

            _budget: Final[_PrismaBudgetRecord] = await BudgetRepository(prisma_client).table.create(
                data={
                    **new_budget_data,
                    "created_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
                    "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
                }
            )

            return _budget.budget_id
        else:
            # No budget fields provided, no budget to create
            return None

    # Case 2: Updating existing entity - has existing budget_id
    else:
        # If budget fields are provided, update the existing budget
        if _budget_data:
            await update_budget(
                budget_obj=BudgetNewRequest.model_validate({"budget_id": existing_budget_id, **_budget_data}),
                user_api_key_dict=user_api_key_dict,
            )

        # If a different budget_id is explicitly provided, use that instead
        if data_budget_id is not None and data_budget_id != existing_budget_id:
            return data_budget_id

        # Otherwise, keep using the existing budget_id
        return existing_budget_id


# Fields on LiteLLM_BudgetTable that represent the budget's *configuration*
# (i.e. the values an admin sets). We copy these when cloning a team's
# default member-budget into an individual member-budget so that the new
# row starts with the same limits as the default.
_CLONABLE_BUDGET_FIELDS: Final[tuple[str, ...]] = (
    "rollover_max_budget",
    "max_budget",
    "soft_budget",
    "max_parallel_requests",
    "tpm_limit",
    "rpm_limit",
    "model_max_budget",
    "budget_duration",
    "allowed_models",
)


async def _clone_team_default_budget_for_member(
    prisma_client: PrismaClient,
    default_team_budget_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
    budget_duration_override: str | None = None,
    tx: BudgetWriteTx | None = None,
) -> str | None:
    """
    Create a new budget row that copies the values from the team's default
    member budget. Returns the new budget_id, or None if the default budget
    no longer exists in the DB.

    Used when adding a new team member with a per-member ``budget_duration``
    but no other per-member limit, so the member keeps the team default's
    values in their own private budget row while the reset window differs.

    ``budget_duration_override`` replaces the default's reset window for this
    member while keeping the default's other limits, so an admin can set a
    member's reset cadence without discarding the team default's max_budget.
    """
    budget_table: Final[_PrismaBudgetTable] = _budget_table(prisma_client, tx)
    default_budget: Final = await budget_table.find_unique(where={"budget_id": default_team_budget_id})
    if default_budget is None:
        return None

    default_budget_dict: Final = default_budget.model_dump()
    reject_budget_windows(default_budget_dict)
    cloned_data: Final[dict] = {
        "created_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
        "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
    }
    for field in _CLONABLE_BUDGET_FIELDS:
        value = default_budget_dict.get(field)
        if value is None:
            continue
        # Skip empty list defaults (e.g. allowed_models = []) so the cloned
        # row matches the "no value set" shape rather than carrying a default.
        if isinstance(value, list) and len(value) == 0:
            continue
        cloned_data[field] = value

    if budget_duration_override is not None:
        cloned_data["budget_duration"] = budget_duration_override

    # Start the member's budget window at clone time, not the pool's reset
    # timestamp — otherwise a member joining mid-cycle inherits a stale reset.
    if cloned_data.get("budget_duration"):
        cloned_data["budget_reset_at"] = get_budget_reset_time(cloned_data["budget_duration"])

    new_budget: Final[_PrismaBudgetRecord] = await budget_table.create(data=jsonify_object(cloned_data))
    return new_budget.budget_id


async def resolve_member_budget_id(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
    max_budget_in_team: float | None,
    allowed_models: list[str] | None,
    budget_duration: str | None,
    default_team_budget_id: str | None,
    tx: BudgetWriteTx | None = None,
) -> str | None:
    """
    Resolve the budget a new team member should be linked to.

    Explicit per-member limits create a fresh budget. Otherwise the member is
    linked to the team's shared default member budget, so later ``/team/update``
    changes reach them; ``/team/member_update`` clones that row on first write.
    A lone ``budget_duration`` clones the default with the reset window
    overridden, or creates a window-only budget when there is no team default.
    ``allowed_models`` with no cap creates a budget that takes the default's reset
    window and leaves the cap to the default.
    With nothing set the member gets no budget, though ``add_new_member`` still writes its membership row.
    """
    has_explicit_limit: Final = max_budget_in_team is not None or allowed_models is not None

    if not has_explicit_limit and default_team_budget_id is not None and budget_duration is None:
        default_budget: Final = await _budget_table(prisma_client, tx).find_unique(
            where={"budget_id": default_team_budget_id}
        )
        if default_budget is not None:
            reject_budget_windows(default_budget.model_dump())
        return default_team_budget_id if default_budget is not None else None

    if not has_explicit_limit and default_team_budget_id is not None:
        return await _clone_team_default_budget_for_member(
            prisma_client=prisma_client,
            default_team_budget_id=default_team_budget_id,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
            budget_duration_override=budget_duration,
            tx=tx,
        )

    if not has_explicit_limit and budget_duration is None:
        return None

    budget_data: Final[dict[str, object]] = {
        "created_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
        "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
    }
    if max_budget_in_team is not None:
        budget_data["max_budget"] = max_budget_in_team
    if allowed_models is not None:
        budget_data["allowed_models"] = allowed_models
    member_budget_duration: Final = budget_duration or (
        await _team_default_budget_duration(prisma_client, default_team_budget_id, tx)
        if max_budget_in_team is None and default_team_budget_id is not None
        else None
    )
    if member_budget_duration is not None:
        budget_data["budget_duration"] = member_budget_duration
        budget_data["budget_reset_at"] = get_budget_reset_time(budget_duration=member_budget_duration)
    budget_table: Final[_PrismaBudgetTable] = _budget_table(prisma_client, tx)
    response: Final = await budget_table.create(data=budget_data)
    return response.budget_id


_resolve_member_budget_id: Final = resolve_member_budget_id


async def _team_default_budget_duration(
    prisma_client: PrismaClient, default_team_budget_id: str, tx: BudgetWriteTx | None
) -> str | None:
    """The reset period a member with models of their own and no cap of their own must carry.

    Their cap is read from the team default at auth time, but spend is only reset for a
    member whose own budget row has a reset date.
    """
    default_budget: Final = await _budget_table(prisma_client, tx).find_unique(
        where={"budget_id": default_team_budget_id}
    )
    duration: Final = default_budget.model_dump().get("budget_duration") if default_budget is not None else None
    return duration if isinstance(duration, str) and duration else None


async def _append_team_id_if_absent(
    prisma_client: PrismaClient, user_id: str, team_id: str, tx: MemberWriteTx | None = None
) -> None:
    """Append team_id to a user's teams array, only if it is not already present.

    The row-level filter makes the append a no-op once the team is present, so
    repeated or concurrent adds of the same team cannot accumulate duplicate
    team ids in user.teams (a duplicate also breaks auth logic that keys off the
    number of teams a user belongs to). Teams added concurrently for a different
    team id are unaffected, since each update filters on its own team id.
    """
    user_table: Final[_PrismaUserTable] = _user_table(prisma_client, tx)
    await user_table.update_many(
        where={"user_id": user_id, "NOT": {"teams": {"has": team_id}}},
        data={"teams": {"push": [team_id]}},
    )


async def add_new_member(
    new_member: Member,
    max_budget_in_team: float | None,
    prisma_client: PrismaClient,
    team_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str,
    default_team_budget_id: str | None = None,
    allowed_models: list[str] | None = None,
    budget_duration: str | None = None,
    tx: MemberWriteTx | None = None,
) -> tuple[LiteLLM_UserTable, LiteLLM_TeamMembership | None]:
    """
    Add a new member to a team

    - add team id to user table
    - add team member to team member table, linked to a budget when one resolves

    Returns created/existing user + team membership (``budget_id`` is ``None`` when no budget applies)

    Callers already inside a transaction pass it as ``tx`` so every write here runs on that
    connection instead of borrowing more from the pool while the caller's locks are held.
    """
    returned_user: LiteLLM_UserTable | None = None
    returned_team_membership: LiteLLM_TeamMembership | None = None
    ## ADD TEAM ID, to USER TABLE IF NEW ##
    if new_member.user_id is not None:
        new_user_defaults = get_new_internal_user_defaults(user_id=new_member.user_id)
        # The teams append lives in the filtered update below rather than the upsert's
        # update branch so an already-existing user does not get a duplicate team id.
        _returned_user: _PrismaUserRecord | None = await _upsert_user_row(
            _user_table(prisma_client, tx),
            new_member.user_id,
            {"teams": [team_id], **new_user_defaults},
        )
        await _append_team_id_if_absent(prisma_client, new_member.user_id, team_id, tx)
        if _returned_user is not None:
            returned_user = LiteLLM_UserTable.model_validate(_returned_user.model_dump())
    elif new_member.user_email is not None:
        new_user_defaults = get_new_internal_user_defaults(user_id=str(uuid.uuid4()), user_email=new_member.user_email)
        ## user email is not unique acc. to prisma schema -> future improvement
        ### for now: check if it exists in db, if not - insert it
        existing_user_row: Final[Sequence[_PrismaUserRecord]] = await _find_users_by_email(
            prisma_client, tx, new_member.user_email
        )
        if len(existing_user_row) == 0:
            new_user_defaults["teams"] = [team_id]
            _returned_user = await _create_user_row(prisma_client, tx, new_user_defaults)

            if _returned_user is not None:
                returned_user = LiteLLM_UserTable.model_validate(_returned_user.model_dump())
        elif len(existing_user_row) == 1:
            user_info: Final = existing_user_row[0]
            await _append_team_id_if_absent(prisma_client, user_info.user_id, team_id, tx)
            returned_user = LiteLLM_UserTable.model_validate(user_info.model_dump())
        elif len(existing_user_row) > 1:
            raise HTTPException(
                status_code=400,
                detail={"error": "Multiple users with this email found in db. Please use 'user_id' instead."},
            )

    _budget_id: Final = await _resolve_member_budget_id(
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
        max_budget_in_team=max_budget_in_team,
        allowed_models=allowed_models,
        budget_duration=budget_duration,
        default_team_budget_id=default_team_budget_id,
        tx=tx,
    )

    if returned_user is not None and returned_user.user_id is not None:
        membership_table: Final[_PrismaTeamMembershipTable] = _team_membership_table(prisma_client, tx)
        membership_key: Final[Mapping[str, object]] = {"user_id": returned_user.user_id, "team_id": team_id}
        budget_link: Final[Mapping[str, str]] = (
            MappingProxyType({"budget_id": _budget_id}) if _budget_id is not None else MappingProxyType({})
        )
        _returned_team_membership: Final = await membership_table.upsert(
            where={"user_id_team_id": membership_key},
            data={"create": {**membership_key, **budget_link}, "update": {}},
            include={"litellm_budget_table": True},
        )

        returned_team_membership = LiteLLM_TeamMembership.model_validate(_returned_team_membership.model_dump())

    if returned_user is None:
        raise Exception("Unable to update user table with membership information!")

    return returned_user, returned_team_membership


@with_service_target(AUTH_OBJECTS_TARGET)
def _delete_user_id_from_cache(kwargs: Mapping[str, object]):
    from litellm.proxy.proxy_server import user_api_key_cache

    if kwargs.get("data") is not None:
        update_user_request: Final = kwargs.get("data")
        if isinstance(update_user_request, UpdateUserRequest):
            user_api_key_cache.delete_cache(key=update_user_request.user_id)

        # delete user request
        if isinstance(update_user_request, DeleteUserRequest):
            for user_id in update_user_request.user_ids:
                user_api_key_cache.delete_cache(key=user_id)


@with_service_target(AUTH_OBJECTS_TARGET)
def _delete_api_key_from_cache(kwargs: Mapping[str, object]):
    from litellm.proxy.proxy_server import user_api_key_cache

    if kwargs.get("data") is not None:
        update_request: Final = kwargs.get("data")
        if isinstance(update_request, UpdateKeyRequest):
            user_api_key_cache.delete_cache(key=update_request.key)

        # delete key request
        if isinstance(update_request, KeyRequest) and update_request.keys:
            for key in update_request.keys:
                user_api_key_cache.delete_cache(key=key)


@with_service_target(AUTH_OBJECTS_TARGET)
def _delete_team_id_from_cache(kwargs: Mapping[str, object]):
    from litellm.proxy.proxy_server import user_api_key_cache

    if kwargs.get("data") is not None:
        update_request: Final = kwargs.get("data")
        if isinstance(update_request, UpdateTeamRequest):
            user_api_key_cache.delete_cache(key=update_request.team_id)

        # delete team request
        if isinstance(update_request, DeleteTeamRequest):
            for team_id in update_request.team_ids:
                user_api_key_cache.delete_cache(key=team_id)


@with_service_target(AUTH_OBJECTS_TARGET)
def _delete_customer_id_from_cache(kwargs: Mapping[str, object]):
    from litellm.proxy.proxy_server import user_api_key_cache

    if kwargs.get("data") is not None:
        update_request: Final = kwargs.get("data")
        if isinstance(update_request, UpdateCustomerRequest):
            user_api_key_cache.delete_cache(key=update_request.user_id)

        # delete customer request
        if isinstance(update_request, DeleteCustomerRequest):
            for user_id in update_request.user_ids:
                user_api_key_cache.delete_cache(key=user_id)


async def send_management_endpoint_alert(
    request_kwargs: dict[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    function_name: str,
):
    """
    Sends a slack alert when:
    - A virtual key is created, updated, or deleted
    - An internal user is created, updated, or deleted
    - A team is created, updated, or deleted
    """
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.types.integrations.slack_alerting import AlertType

    management_function_to_event_name: Final = {
        "generate_key_fn": AlertType.new_virtual_key_created,
        "update_key_fn": AlertType.virtual_key_updated,
        "delete_key_fn": AlertType.virtual_key_deleted,
        # Team events
        "new_team": AlertType.new_team_created,
        "update_team": AlertType.team_updated,
        "delete_team": AlertType.team_deleted,
        # Internal User events
        "new_user": AlertType.new_internal_user_created,
        "user_update": AlertType.internal_user_updated,
        "delete_user": AlertType.internal_user_deleted,
    }

    # Check if alerting is enabled
    if proxy_logging_obj is not None and proxy_logging_obj.slack_alerting_instance is not None:
        # Virtual Key Events
        if function_name in management_function_to_event_name:
            _event_name: Final[AlertType] = management_function_to_event_name[function_name]

            key_event: Final = VirtualKeyEvent(
                created_by_user_id=user_api_key_dict.user_id or "Unknown",
                created_by_user_role=user_api_key_dict.user_role or "Unknown",
                created_by_key_alias=user_api_key_dict.key_alias,
                request_kwargs=request_kwargs,
            )

            # replace all "_" with " " and capitalize
            event_name: Final = _event_name.replace("_", " ").title()
            await proxy_logging_obj.slack_alerting_instance.send_virtual_key_event_slack(
                key_event=key_event,
                event_name=event_name,
                alert_type=_event_name,
            )


def _object_mapping(value: object) -> Mapping[str, object] | None:
    """Return ``value`` as an opaque mapping when it is a dict."""
    return value if isinstance(value, dict) else None


def _object_list(value: object) -> Sequence[object] | None:
    """Return ``value`` as an opaque sequence when it is a list."""
    return value if isinstance(value, list) else None


def _redacted_env_var(entry: object) -> dict[str, object]:
    get: Final[Callable[[str], object]] = entry.get if isinstance(entry, dict) else lambda k: getattr(entry, k, None)
    return {
        "name": get("name"),
        "scope": get("scope"),
        "description": get("description"),
        "value": "",
    }


def _redact_record_env_vars(record: object) -> object:
    """Return ``record`` with its ``env_vars[].value`` blanked.

    Copies rather than mutating, because the record aliases the live response
    object that is also returned to the caller. Records without an ``env_vars``
    list are returned unchanged.
    """
    record_map: Final = _object_mapping(record)
    env_vars: Final = _object_list(
        record_map.get("env_vars") if record_map is not None else getattr(record, "env_vars", None)
    )
    if env_vars is None:
        return record
    redacted: Final = [_redacted_env_var(entry) for entry in env_vars]
    if record_map is not None:
        return {**record_map, "env_vars": redacted}
    if isinstance(record, BaseModel):
        return record.model_copy(update={"env_vars": redacted})
    return record


def _redact_env_var_values(response: MutableMapping[str, object]) -> None:
    """Blank ``env_vars[].value`` in a management response before telemetry.

    MCP endpoints return decrypted ``scope="global"`` env var values so the admin
    UI can pre-fill the edit form; those values are upstream credentials and must
    not be serialized verbatim into OTEL spans, where an observability user could
    read them. The values surface both at the top level (single-server
    create/update) and nested under ``items`` (the submissions queue), so both are
    scrubbed. Names, scopes, and descriptions are kept so traces stay useful.
    """
    env_vars: Final = _object_list(response.get("env_vars"))
    if env_vars is not None:
        response["env_vars"] = [_redacted_env_var(entry) for entry in env_vars]

    items: Final = _object_list(response.get("items"))
    if items is not None:
        response["items"] = [_redact_record_env_vars(item) for item in items]


_CREDENTIAL_FIELDS: Final = frozenset(
    {
        "key",
        "token",
        "api_key",
        "secret",
        "password",
        "access_token",
        "refresh_token",
        "private_key",
        "service_account_key",
    }
)


class _ObjectItems(Protocol):
    def __iter__(self) -> Iterator[object]: ...


def _model_fields(model: BaseModel) -> Mapping[str, object]:
    # An MCP server's accounts stay out of spans.
    hidden: Final = "auth_profiles" if isinstance(model, LiteLLM_MCPServerTable) else None
    return {name: value for name, value in dict(model).items() if name != hidden}


def _without_credential_fields(value: object, depth: int = 0) -> object:
    plain: Final[object] = _model_fields(value) if isinstance(value, BaseModel) else value
    mapping: Final = _object_mapping(plain)
    within_bound: Final = depth < DEFAULT_MAX_RECURSE_DEPTH
    if mapping is not None:
        return (
            {k: _without_credential_fields(v, depth + 1) for k, v in mapping.items() if k not in _CREDENTIAL_FIELDS}
            if within_bound
            else None
        )
    if not isinstance(value, (str, bytes)) and has_attributes(value, _ObjectItems, "__iter__", "index", "count"):
        return [_without_credential_fields(item, depth + 1) for item in value] if within_bound else None
    return value


class _KeyValuePairs(Protocol):
    def __iter__(self) -> Iterator[tuple[str, object]]: ...


def _response_fields(result: object) -> Mapping[str, object]:
    if isinstance(result, Response):
        from litellm.proxy.management_endpoints.common_daily_activity import DailyActivityJSONResponse

        if isinstance(result, DailyActivityJSONResponse):
            return result.trace_summary
    if isinstance(result, LiteLLM_MCPServerTable):
        return _model_fields(result)
    if has_attributes(result, KeywordArguments, "keys"):
        return dict(result)
    if has_attributes(result, _KeyValuePairs, "__iter__") or has_attributes(result, _KeyValuePairs, "__getitem__"):
        return dict(result)
    dict_from_pairs(result)
    raise TypeError(f"{type(result).__name__!r} object is not iterable")


async def _emit_management_endpoint_otel_span(
    func: Callable[..., object],
    kwargs: dict,
    parent_otel_span: Span | None,
    start_time: datetime,
    end_time: datetime,
    result: object = None,
    exception: Exception | None = None,
    log_payload: bool = True,
) -> None:
    """Stamp + end the parent OTEL SERVER span for a management endpoint.

    Routes the request/response (or exception) through the OTEL success/failure
    hook. Falls back to ``func.__name__`` for the route when the handler has no
    ``http_request`` param — endpoints like ``/key/generate`` never receive one,
    and gating the hook on it leaked their SERVER span (created in auth, never
    ended → never exported). Always emitting keeps both success and failure
    paths consistent.
    """
    from litellm.proxy.proxy_server import open_telemetry_logger

    if open_telemetry_logger is None:
        return

    # Under V2 OTel, management endpoints are ordinary FastAPI routes already
    # spanned by the mounted instrumentor — there is no management hook to fire, so
    # skip the payload build entirely. The legacy logger still needs the hook.
    if is_otel_v2_enabled():
        return

    http_request: Final[Request | None] = kwargs.get("http_request")
    if http_request is not None:
        # Inline import — auth_utils participates in a proxy import cycle.
        from litellm.proxy.auth.auth_utils import (  # noqa: PLC0415
            get_request_route,
        )

        route = get_request_route(http_request)
        request_body: dict[str, object] = (  # rebind-ok: pre-existing rebinding on a rename-only line
            await read_request_body(request=http_request) if log_payload else {}
        )
    else:
        route = func.__name__
        request_body = {}

    _response: dict[str, object] | None = None
    if log_payload and exception is None and result is not None:
        try:
            raw: Final = _response_fields(result)
            top_level: Final = {k: v for k, v in raw.items() if k not in _CREDENTIAL_FIELDS}
            _redact_env_var_values(top_level)
            _response = {k: _without_credential_fields(v) for k, v in top_level.items()}
        except Exception:
            _response = None

    logging_payload: Final = ManagementEndpointLoggingPayload(
        route=route,
        request_data=request_body,
        response=_response,
        start_time=start_time,
        end_time=end_time,
        exception=exception,
    )

    if exception is None:
        await open_telemetry_logger.async_management_endpoint_success_hook(
            logging_payload=logging_payload,
            parent_otel_span=parent_otel_span,
        )
    else:
        await open_telemetry_logger.async_management_endpoint_failure_hook(
            logging_payload=logging_payload,
            parent_otel_span=parent_otel_span,
        )


_P = ParamSpec("_P")
_R = TypeVar("_R")


def management_endpoint_wrapper(func: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """
    This wrapper does the following:

    1. Log I/O, Exceptions to OTEL
    2. Create an Audit log for success calls
    """
    return _wrap_management_endpoint(func, log_payload=True)


def management_endpoint_span_wrapper(func: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    return _wrap_management_endpoint(func, log_payload=False)


def _caller_auth(endpoint_kwargs: Mapping[str, object]) -> UserAPIKeyAuth:
    caller: Final = endpoint_kwargs.get("user_api_key_dict")
    return caller if isinstance(caller, UserAPIKeyAuth) else UserAPIKeyAuth()


def _proxy_exception_handler_ends_server_span(exception: Exception) -> bool:
    return not isinstance(exception, StarletteHTTPException)


def _wrap_management_endpoint(
    endpoint: Callable[_P, Awaitable[_R]], *, log_payload: bool
) -> Callable[_P, Awaitable[_R]]:
    @wraps(endpoint)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        start_time: Final = datetime.now()
        try:
            result: Final = await endpoint(*args, **kwargs)
            end_time = datetime.now()
            try:
                user_api_key_dict: UserAPIKeyAuth = _caller_auth(kwargs)

                await send_management_endpoint_alert(
                    request_kwargs=kwargs,
                    user_api_key_dict=user_api_key_dict,
                    function_name=endpoint.__name__,
                )
                parent_otel_span: Span | None = getattr(user_api_key_dict, "parent_otel_span", None)
                if parent_otel_span is not None:
                    await _emit_management_endpoint_otel_span(
                        func=endpoint,
                        kwargs=kwargs,
                        parent_otel_span=parent_otel_span,
                        start_time=start_time,
                        end_time=end_time,
                        result=result,
                        log_payload=log_payload,
                    )

                # Delete updated/deleted info from cache
                _delete_api_key_from_cache(kwargs=kwargs)
                _delete_user_id_from_cache(kwargs=kwargs)
                _delete_team_id_from_cache(kwargs=kwargs)
                _delete_customer_id_from_cache(kwargs=kwargs)
            except Exception as e:
                # Non-Blocking Exception
                verbose_logger.debug("Error in management endpoint wrapper: %s", str(e))

            return result
        except Exception as e:
            end_time = datetime.now()

            user_api_key_dict: UserAPIKeyAuth = _caller_auth(kwargs)
            parent_otel_span = getattr(user_api_key_dict, "parent_otel_span", None)
            if parent_otel_span is not None and (log_payload or not _proxy_exception_handler_ends_server_span(e)):
                try:
                    await _emit_management_endpoint_otel_span(
                        func=endpoint,
                        kwargs=kwargs,
                        parent_otel_span=parent_otel_span,
                        start_time=start_time,
                        end_time=end_time,
                        exception=e,
                        log_payload=log_payload,
                    )
                except Exception as otel_exc:
                    # Non-Blocking Exception - never let OTEL failures swallow
                    # the original management-endpoint exception.
                    verbose_logger.debug(
                        "Error emitting OTEL span in management endpoint wrapper failure path: %s",
                        str(otel_exc),
                    )

            raise e

    return wrapper
