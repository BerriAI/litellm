"""
User repository for database operations on LiteLLM_UserTable.
"""

import asyncio
import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from contextvars import ContextVar
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Json, JsonValue, TypeAdapter
from typing_extensions import ReadOnly

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.models.user import LiteLLM_UserTable, SCIMPlaceholder
from litellm.repositories import rust_database
from litellm.repositories.base_repository import BaseRepository, DbRecord, record_to_dict
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustUserRepository

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_models

_JSON_ENCODED_COLUMNS: Final = frozenset({"metadata", "model_spend", "model_max_budget", "budget_limits"})


class _AuthLookupOptions(TypedDict, total=False):
    read_only: ReadOnly[bool]


class LensUserPrivacy(BaseModel):
    model_config = ConfigDict(frozen=True)

    opted_out: bool
    excluded: bool


class _PrivacyWriter(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


class _PrivacyClient(Protocol):
    @property
    def writer_db(self) -> _PrivacyWriter: ...


_PRIVACY_ROWS: Final = TypeAdapter(tuple[LensUserPrivacy, ...])
_PRIVACY_USER_IDS: Final = TypeAdapter(tuple[dict[str, str], ...])
_GET_LENS_PRIVACY_SQL: Final = """
SELECT lens_self_opted_out AS opted_out, lens_admin_excluded AS excluded
FROM "LiteLLM_UserTable" WHERE user_id = $1
"""
_SET_LENS_PRIVACY_SQL: Final = """
UPDATE "LiteLLM_UserTable"
SET lens_self_opted_out = COALESCE($2::boolean, lens_self_opted_out),
    lens_admin_excluded = COALESCE($3::boolean, lens_admin_excluded)
WHERE user_id = $1
RETURNING lens_self_opted_out AS opted_out, lens_admin_excluded AS excluded
"""

_SHADOWING_PLACEHOLDERS_SQL: Final = """
SELECT p.user_id AS placeholder_user_id,
       array_agg(r.user_id ORDER BY r.user_id) AS resolved_user_ids,
       p.teams AS team_ids
FROM "LiteLLM_UserTable" p
JOIN "LiteLLM_UserTable" r
  ON r.user_id <> p.user_id
 AND (r.sso_user_id = p.user_id OR LOWER(r.user_email) = LOWER(p.user_id))
WHERE p.sso_user_id IS NULL
  AND NOT EXISTS (SELECT 1 FROM "LiteLLM_VerificationToken" k WHERE k.user_id = p.user_id)
GROUP BY p.user_id, p.teams
ORDER BY p.user_id
"""

_PLACEHOLDER_ROWS_ADAPTER: Final = TypeAdapter(tuple[SCIMPlaceholder, ...])
_FREE_SSO_CREATION: Final[ContextVar[tuple[str | None, object] | None]] = ContextVar("free_sso_creation", default=None)


@contextmanager
def free_sso_user_creation(user_id: str | None, *, enabled: bool = True) -> Generator[None]:
    token: Final = _FREE_SSO_CREATION.set((user_id, asyncio.current_task()) if enabled else None)
    try:
        yield
    finally:
        _FREE_SSO_CREATION.reset(token)


class NewUserDefaults(BaseModel):
    """The keys of ``default_internal_user_params`` stored on a user created at sign-in. Its other keys are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    user_role: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    models: tuple[str, ...] | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    max_parallel_requests: int | None = None
    user_alias: str | None = None
    team_id: str | None = None
    organization_id: str | None = None
    object_permission_id: str | None = None
    password_reset_required: bool | None = None
    metadata: Mapping[str, JsonValue] | Json[Mapping[str, JsonValue]] | None = None
    allowed_cache_controls: tuple[str, ...] | None = None
    policies: tuple[str, ...] | None = None
    model_max_budget: Mapping[str, JsonValue] | Json[Mapping[str, JsonValue]] | None = None


def _json_text(value: Mapping[str, JsonValue] | None) -> str | None:
    return None if value is None else json.dumps(dict(value))


_DEFAULTS_HANDLED_ELSEWHERE: Final = frozenset({"teams", "available_teams", "budget_limits"})


def unstored_default_keys(default_params: Mapping[str, object]) -> tuple[str, ...]:
    """The ``default_internal_user_params`` keys a user created at sign-in is left without."""
    return tuple(sorted(default_params.keys() - NewUserDefaults.model_fields.keys() - _DEFAULTS_HANDLED_ELSEWHERE))


class InsertedUser(NamedTuple):
    """The user now stored, None when the one that beat this insert is gone again, and whether this insert wrote it."""

    user: LiteLLM_UserTable | None
    created: bool


class _UserDb(Protocol):
    @property
    def litellm_usertable(self) -> TableActions["prisma_models.LiteLLM_UserTable"]: ...


class _UserTransaction(_UserDb, Protocol):
    async def execute_raw(self, query: str) -> int: ...

    async def query_raw(self, query: str, *args: object) -> object: ...


class _PrismaClientView(Protocol):
    def tx(self) -> AbstractAsyncContextManager[_UserTransaction]: ...


class _UserTable(PrismaTableRepository["prisma_models.LiteLLM_UserTable"]):
    table_name = "litellm_usertable"


async def _count_billable_users(table: TableActions["prisma_models.LiteLLM_UserTable"]) -> int:
    from prisma import Json

    total: Final = await table.count()
    deactivated: Final = await table.count(where={"metadata": {"path": ["scim_active"], "equals": Json(False)}})
    return max(0, total - deactivated)


class UserRepository(BaseRepository[LiteLLM_UserTable]):
    """Repository for user database operations."""

    def __init__(self, prisma_client: object, *, use_writer: bool = False) -> None:
        super().__init__(prisma_client)
        self._use_writer = use_writer

    @property
    def table(self) -> TableActions["prisma_models.LiteLLM_UserTable"]:
        return _UserTable(self._prisma_client, use_writer=self._use_writer).table

    @property
    def model_class(self) -> type[LiteLLM_UserTable]:
        return LiteLLM_UserTable

    def _to_model(self, record: DbRecord | None) -> LiteLLM_UserTable | None:
        """Convert a database record to a User model."""
        if record is None:
            return None

        return LiteLLM_UserTable.model_validate(
            {
                column: json.loads(value) if column in _JSON_ENCODED_COLUMNS and isinstance(value, str) else value
                for column, value in record_to_dict(record).items()
            }
        )

    async def find_by_id(self, id_value: str, id_field: str = "user_id") -> LiteLLM_UserTable | None:
        return await super().find_by_id(id_value, id_field)

    @property
    def _privacy_writer(self) -> _PrivacyWriter:
        return require_attributes(self._connected_client(), _PrivacyClient, "writer_db").writer_db

    async def list_lens_exclusions(self, cursor: str | None, limit: int) -> tuple[str, ...]:
        rows: Final = _PRIVACY_USER_IDS.validate_python(
            await self._privacy_writer.query_raw(
                'SELECT user_id FROM "LiteLLM_UserTable" WHERE lens_admin_excluded '
                "AND ($1::text IS NULL OR user_id > $1) "
                "ORDER BY user_id LIMIT $2",
                cursor,
                limit,
            )
        )
        return tuple(row["user_id"] for row in rows)

    async def blocked_lens_owners(self, user_ids: frozenset[str]) -> frozenset[str]:
        rows: Final = _PRIVACY_USER_IDS.validate_python(
            await self._privacy_writer.query_raw(
                'SELECT user_id FROM "LiteLLM_UserTable" WHERE (lens_self_opted_out OR lens_admin_excluded) '
                "AND user_id IN (SELECT jsonb_array_elements_text($1::jsonb))",
                json.dumps(tuple(user_ids)),
            )
        )
        return frozenset(row["user_id"] for row in rows)

    async def lens_privacy(self, user_id: str) -> LensUserPrivacy | None:
        rows: Final = _PRIVACY_ROWS.validate_python(
            await self._privacy_writer.query_raw(_GET_LENS_PRIVACY_SQL, user_id)
        )
        return rows[0] if rows else None

    async def set_lens_privacy(
        self, user_id: str, *, opted_out: bool | None = None, excluded: bool | None = None
    ) -> LensUserPrivacy | None:
        rows: Final = _PRIVACY_ROWS.validate_python(
            await self._privacy_writer.query_raw(_SET_LENS_PRIVACY_SQL, user_id, opted_out, excluded)
        )
        return rows[0] if rows else None

    async def resolve_for_auth(
        self,
        user_id: str,
        *,
        sso_user_id: str | None,
        user_email: str | None,
        email_verified: bool | None,
        links_any_user: bool,
        use_writer: bool = False,
        read_only: bool = False,
    ) -> LiteLLM_UserTable | None:
        """Match a sign-in by id, SSO id or email, linking the identity unless read_only is set."""
        options: Final[_AuthLookupOptions] = {"read_only": True} if read_only else {}
        payload: Final = await rust_database.required_repository(RustUserRepository).resolve(
            user_id,
            sso_user_id=sso_user_id,
            user_email=user_email,
            email_verified=email_verified,
            links_any_user=links_any_user,
            use_writer=use_writer,
            **options,
        )
        return rust_database.decode(LiteLLM_UserTable, payload)

    async def email_belongs_to_another_user(self, user_email: str, user_id: str) -> bool:
        return await rust_database.required_repository(RustUserRepository).email_belongs_to_another_user(
            user_email, user_id
        )

    async def backfill_email(self, user_id: str, user_email: str, *, links_any_user: bool) -> str | None:
        """The email stored on ``user_id`` once a null email is filled with ``user_email``, or None when another
        user holds it or the row is gone."""
        return await rust_database.required_repository(RustUserRepository).backfill_email(
            user_id, user_email, links_any_user=links_any_user
        )

    async def set_role(self, user_id: str, user_role: str) -> LiteLLM_UserTable | None:
        """The user with its role set to ``user_role``, or None when no row has that id."""
        payload: Final = await rust_database.required_repository(RustUserRepository).set_role(user_id, user_role)
        return rust_database.decode(LiteLLM_UserTable, payload)

    async def insert_for_auth(
        self,
        user_id: str,
        *,
        sso_user_id: str | None,
        user_email: str | None,
        links_any_user: bool,
        defaults: NewUserDefaults,
        budget_reset_at: datetime | None,
        budget_limits_json: str | None,
    ) -> InsertedUser:
        """Creates the user a sign-in names. The email is stored unless another user holds it and the SSO id only
        while ``links_any_user`` is off. A sign-in that loses to a concurrent one gets the user that won."""
        created, payload = await rust_database.required_repository(RustUserRepository).insert(
            user_id,
            sso_user_id=sso_user_id,
            user_email=user_email,
            links_any_user=links_any_user,
            user_role=defaults.user_role,
            max_budget=defaults.max_budget,
            budget_duration=defaults.budget_duration,
            budget_reset_at=None if budget_reset_at is None else budget_reset_at.timestamp(),
            models=defaults.models,
            budget_limits=budget_limits_json,
            tpm_limit=defaults.tpm_limit,
            rpm_limit=defaults.rpm_limit,
            max_parallel_requests=defaults.max_parallel_requests,
            user_alias=defaults.user_alias,
            team_id=defaults.team_id,
            organization_id=defaults.organization_id,
            object_permission_id=defaults.object_permission_id,
            password_reset_required=defaults.password_reset_required,
            metadata=_json_text(defaults.metadata),
            allowed_cache_controls=defaults.allowed_cache_controls,
            policies=defaults.policies,
            model_max_budget=_json_text(defaults.model_max_budget),
        )
        return InsertedUser(rust_database.decode(LiteLLM_UserTable, payload), created)

    async def find_by_email(self, user_email: str) -> LiteLLM_UserTable | None:
        """Find a user by email."""
        records: Final = await self.find_many(where={"user_email": user_email})
        return records[0] if records else None

    async def find_by_emails(self, user_emails: Sequence[str]) -> Sequence[LiteLLM_UserTable]:
        """Every user whose email matches one of ``user_emails``, ignoring case.

        A roster entry stored by email can differ in case from its user row (member_add
        resolves emails case-insensitively), so an exact match would miss it. The list goes
        out in slices of ``IN_LIST_CHUNK_SIZE`` so one statement stays under Postgres's
        bind-parameter cap; ``chunked_in.find_many_in`` cannot carry the insensitive mode.
        """
        unique: Final = sorted(frozenset(user_emails))
        pages: Final = tuple(
            [
                await self.find_many(
                    where={
                        "user_email": {
                            # bounded-ok: sliced to IN_LIST_CHUNK_SIZE values per statement
                            "in": unique[start : start + IN_LIST_CHUNK_SIZE],
                            "mode": "insensitive",
                        }
                    }
                )
                for start in range(0, len(unique), IN_LIST_CHUNK_SIZE)
            ]
        )
        return tuple(chain.from_iterable(pages))

    async def find_by_sso_id(self, sso_user_id: str) -> LiteLLM_UserTable | None:
        """Find a user by SSO ID."""
        return await self.find_by_id(sso_user_id, id_field="sso_user_id")

    async def find_by_organization_id(self, organization_id: str) -> list[LiteLLM_UserTable]:
        """Find all users in an organization."""
        return await self.find_many(where={"organization_id": organization_id})

    async def find_by_team_id(self, team_id: str) -> list[LiteLLM_UserTable]:
        """Find all users in a team."""
        return await self.find_many(where={"teams": {"has": team_id}})

    async def find_shadowing_placeholders(self, tx: "Prisma") -> tuple[SCIMPlaceholder, ...]:
        """Users with no SSO id and no virtual keys whose id is another user's SSO id or email."""
        rows: Final = await tx.query_raw(_SHADOWING_PLACEHOLDERS_SQL)
        return _PLACEHOLDER_ROWS_ADAPTER.validate_python(rows)

    async def count_billable_users(self) -> int:
        """Number of users that count toward the license seat limit.

        Every user is billable except those SCIM-deactivated
        (metadata.scim_active == false). Rows where scim_active is absent,
        null, or true all count, so seats are counted as total users minus
        the deactivated ones.
        """
        return await _count_billable_users(self.table)

    async def _upsert_user_with_alias_lock(
        self,
        data: Mapping[str, object],
        normalized_alias: str,
        *,
        allow_existing: bool,
    ) -> "prisma_models.LiteLLM_UserTable | None":
        from litellm.proxy.management_helpers.user_alias import (
            check_duplicate_user_alias,
            lock_user_aliases_in_tx,
        )

        tx_client: Final = require_attributes(self._connected_client(), _PrismaClientView, "tx")
        async with tx_client.tx() as transaction:
            await lock_user_aliases_in_tx(transaction, (normalized_alias,))
            raw_uid: Final = data.get("user_id")
            user_id_str: Final = raw_uid if isinstance(raw_uid, str) else None
            if allow_existing and user_id_str is not None:
                existing_row: Final = await transaction.litellm_usertable.find_unique(where={"user_id": user_id_str})
                if existing_row is not None:
                    return existing_row
            await check_duplicate_user_alias(
                normalized_alias,
                self._prisma_client,
                exclude_user_id=user_id_str if allow_existing else None,
                tx=transaction,
            )
            if not allow_existing:
                return await transaction.litellm_usertable.create(data=dict(data))
            return await transaction.litellm_usertable.upsert(
                where={"user_id": data["user_id"]}, data={"create": dict(data), "update": {}}
            )

    async def upsert_user(
        self, data: Mapping[str, object], *, allow_existing: bool = True
    ) -> "prisma_models.LiteLLM_UserTable | None":
        """Return the user row, or None when a new free SSO user would exceed capacity."""
        from litellm.proxy.management_helpers.user_alias import (
            check_duplicate_user_alias,
            lock_user_aliases_in_tx,
            normalize_user_alias,
            supports_prisma_tx,
        )

        raw_alias: Final = data.get("user_alias")
        normalized_alias: Final = normalize_user_alias(raw_alias) if isinstance(raw_alias, str) else None
        scope: Final = _FREE_SSO_CREATION.get()
        enforce_free_sso: Final = not (
            scope is None
            or (scope[0] is not None and scope[0] != data["user_id"])
            or scope[1] is not asyncio.current_task()
        )
        if not enforce_free_sso:
            if normalized_alias is not None and supports_prisma_tx(self._prisma_client):
                return await self._upsert_user_with_alias_lock(data, normalized_alias, allow_existing=allow_existing)
            if not allow_existing:
                return await self.table.create(data=dict(data))
            return await self.table.upsert(
                where={"user_id": data["user_id"]}, data={"create": dict(data), "update": {}}
            )

        client: Final = require_attributes(self._connected_client(), _PrismaClientView, "tx")
        async with client.tx() as transaction:
            await transaction.execute_raw("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            await transaction.query_raw("SELECT 1 AS locked FROM pg_advisory_xact_lock(468530001)")
            if normalized_alias is not None:
                await lock_user_aliases_in_tx(transaction, (normalized_alias,))
            existing: Final = await transaction.litellm_usertable.find_unique(where={"user_id": data["user_id"]})
            if existing is not None:
                return existing
            if await _count_billable_users(transaction.litellm_usertable) >= 5:
                return None
            if normalized_alias is not None:
                await check_duplicate_user_alias(
                    normalized_alias,
                    self._prisma_client,
                    tx=transaction,
                )
            return await transaction.litellm_usertable.upsert(
                where={"user_id": data["user_id"]}, data={"create": dict(data), "update": {}}
            )

    async def create_user(
        self,
        user_id: str,
        user_alias: str | None = None,
        team_id: str | None = None,
        sso_user_id: str | None = None,
        organization_id: str | None = None,
        password: str | None = None,
        teams: list[str] | None = None,
        user_role: str | None = None,
        max_budget: float | None = None,
        user_email: str | None = None,
        models: list[str] | None = None,
        metadata: Mapping[str, object] | None = None,
        max_parallel_requests: int | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        budget_duration: str | None = None,
        allowed_cache_controls: list[str] | None = None,
        policies: list[str] | None = None,
        object_permission_id: str | None = None,
    ) -> LiteLLM_UserTable:
        """Create a new user."""
        data: Final[dict[str, object]] = {"user_id": user_id}
        if user_alias is not None:
            data["user_alias"] = user_alias
        if team_id is not None:
            data["team_id"] = team_id
        if sso_user_id is not None:
            data["sso_user_id"] = sso_user_id
        if organization_id is not None:
            data["organization_id"] = organization_id
        if password is not None:
            data["password"] = password
        if teams is not None:
            data["teams"] = teams
        if user_role is not None:
            data["user_role"] = user_role
        if max_budget is not None:
            data["max_budget"] = max_budget
        if user_email is not None:
            data["user_email"] = user_email
        if models is not None:
            data["models"] = models
        if metadata is not None:
            data["metadata"] = json.dumps(metadata)
        if max_parallel_requests is not None:
            data["max_parallel_requests"] = max_parallel_requests
        if tpm_limit is not None:
            data["tpm_limit"] = tpm_limit
        if rpm_limit is not None:
            data["rpm_limit"] = rpm_limit
        if budget_duration is not None:
            data["budget_duration"] = budget_duration
        if allowed_cache_controls is not None:
            data["allowed_cache_controls"] = allowed_cache_controls
        if policies is not None:
            data["policies"] = policies
        if object_permission_id is not None:
            data["object_permission_id"] = object_permission_id

        return await self.create(data)

    async def update_user(
        self,
        user_id: str,
        user_alias: str | None = None,
        team_id: str | None = None,
        sso_user_id: str | None = None,
        organization_id: str | None = None,
        password: str | None = None,
        teams: list[str] | None = None,
        user_role: str | None = None,
        max_budget: float | None = None,
        user_email: str | None = None,
        models: list[str] | None = None,
        metadata: Mapping[str, object] | None = None,
        max_parallel_requests: int | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        budget_duration: str | None = None,
        allowed_cache_controls: list[str] | None = None,
        policies: list[str] | None = None,
        object_permission_id: str | None = None,
    ) -> LiteLLM_UserTable | None:
        """Update a user."""
        data: Final[dict[str, object]] = {}
        if user_alias is not None:
            data["user_alias"] = user_alias
        if team_id is not None:
            data["team_id"] = team_id
        if sso_user_id is not None:
            data["sso_user_id"] = sso_user_id
        if organization_id is not None:
            data["organization_id"] = organization_id
        if password is not None:
            data["password"] = password
        if teams is not None:
            data["teams"] = teams
        if user_role is not None:
            data["user_role"] = user_role
        if max_budget is not None:
            data["max_budget"] = max_budget
        if user_email is not None:
            data["user_email"] = user_email
        if models is not None:
            data["models"] = models
        if metadata is not None:
            data["metadata"] = json.dumps(metadata)
        if max_parallel_requests is not None:
            data["max_parallel_requests"] = max_parallel_requests
        if tpm_limit is not None:
            data["tpm_limit"] = tpm_limit
        if rpm_limit is not None:
            data["rpm_limit"] = rpm_limit
        if budget_duration is not None:
            data["budget_duration"] = budget_duration
        if allowed_cache_controls is not None:
            data["allowed_cache_controls"] = allowed_cache_controls
        if policies is not None:
            data["policies"] = policies
        if object_permission_id is not None:
            data["object_permission_id"] = object_permission_id

        return await self.update(user_id, data, id_field="user_id")

    async def delete_user(self, user_id: str) -> LiteLLM_UserTable | None:
        """Delete a user."""
        return await self.delete(user_id, id_field="user_id")

    async def update_spend(self, user_id: str, spend: float) -> LiteLLM_UserTable | None:
        """Update user spend."""
        return await self.update(user_id, {"spend": spend}, id_field="user_id")

    async def add_to_team(self, user_id: str, team_id: str) -> LiteLLM_UserTable | None:
        """Add a user to a team using atomic array push operation."""
        if not await self.exists(user_id, id_field="user_id"):
            return None

        return await self.update(user_id, {"teams": {"push": team_id}}, id_field="user_id")

    async def remove_from_team(self, user_id: str, team_id: str) -> LiteLLM_UserTable | None:
        """Remove a user from a team.

        Note: Prisma doesn't support atomic array removal, so we use a
        read-modify-write pattern here. For high-concurrency scenarios,
        consider using raw SQL with array_remove().
        """
        user: Final = await self.find_by_id(user_id)
        if user is None:
            return None

        teams: Final = [t for t in user.teams if t != team_id]
        return await self.update(user_id, {"teams": teams}, id_field="user_id")
