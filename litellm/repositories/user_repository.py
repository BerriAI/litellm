"""
User repository for database operations on LiteLLM_UserTable.
"""

import asyncio
import json
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final, NamedTuple, TypedDict

from pydantic import BaseModel, ConfigDict, Json, JsonValue, TypeAdapter
from typing_extensions import ReadOnly

from litellm import repositories
from litellm.models.user import LiteLLM_UserTable, SCIMPlaceholder
from litellm.repositories import rust_database
from litellm.repositories import transactions as database_transactions
from litellm.repositories.base_repository import BaseRepository, DbRecord, record_to_dict
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE, fetch_in_chunks
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.row_values import insert_or_read
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.rust_bridge._rust import RustUserRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models

_JSON_ENCODED_COLUMNS: Final = frozenset({"metadata", "model_spend", "model_max_budget", "budget_limits"})


class _AuthLookupOptions(TypedDict, total=False):
    read_only: ReadOnly[bool]


class LensUserPrivacy(BaseModel):
    model_config = ConfigDict(frozen=True)

    opted_out: bool
    excluded: bool


_USER_METADATA: Final = TypeAdapter(dict[str, JsonValue])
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


class _UserTable(PrismaTableRepository["prisma_models.LiteLLM_UserTable"]):
    table_name = "litellm_usertable"


async def _insert_or_read(
    users: "repositories.rows.UserRowsRepository", user_id: str, data: Mapping[str, object]
) -> "prisma_models.LiteLLM_UserTable":
    return await insert_or_read(
        lambda: users.insert_user_if_new(data), lambda: users.record_by_user_id(user_id, use_writer=True)
    )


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

    async def find_by_ids(self, ids: Iterable[str]) -> list[LiteLLM_UserTable]:
        rows: Final = await fetch_in_chunks(
            ids,
            lambda chunk: repositories.rows.UserRowsRepository(self.prisma_client).records_by_user_id_in(
                chunk, use_writer=self._use_writer
            ),
        )
        return self._to_model_list(rows)

    async def find_by_sso_ids(self, ids: Iterable[str]) -> list[LiteLLM_UserTable]:
        rows: Final = await fetch_in_chunks(
            ids,
            lambda chunk: repositories.rows.UserRowsRepository(self.prisma_client).records_by_sso_user_id_in(
                chunk, use_writer=self._use_writer
            ),
        )
        return self._to_model_list(rows)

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
        users: Final = repositories.rows.UserRowsRepository(self.prisma_client)
        if id_field == "user_id":
            return self._to_model(await users.record_by_user_id(id_value, use_writer=self._use_writer))
        if id_field == "sso_user_id":
            return self._to_model(await users.record_by_sso_user_id(id_value, use_writer=self._use_writer))
        raise ValueError(f"Unknown unique field {id_field!r}")

    async def list_lens_exclusions(self, cursor: str | None, limit: int) -> tuple[str, ...]:
        return tuple(await rust_database.required_repository(RustUserRepository).lens_exclusions(cursor, limit))

    async def blocked_lens_owners(self, user_ids: frozenset[str]) -> frozenset[str]:
        return frozenset(
            await rust_database.required_repository(RustUserRepository).blocked_lens_owners(tuple(user_ids))
        )

    async def deactivate(self, user_id: str) -> Mapping[str, object] | None:
        """Mark the user deactivated in one statement, keeping metadata written since the row was read.

        Returns the stored metadata, or None when the user no longer exists."""
        metadata: Final = await rust_database.required_repository(RustUserRepository).deactivate(user_id)
        return None if metadata is None else _USER_METADATA.validate_json(metadata)

    async def lens_privacy(self, user_id: str) -> LensUserPrivacy | None:
        return rust_database.decode(
            LensUserPrivacy, await rust_database.required_repository(RustUserRepository).lens_privacy(user_id)
        )

    async def set_lens_privacy(
        self, user_id: str, *, opted_out: bool | None = None, excluded: bool | None = None
    ) -> LensUserPrivacy | None:
        stored: Final = await rust_database.required_repository(RustUserRepository).set_lens_privacy(
            user_id, opted_out=opted_out, excluded=excluded
        )
        return rust_database.decode(LensUserPrivacy, stored)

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

    async def find_by_emails(self, user_emails: Sequence[str]) -> Sequence[LiteLLM_UserTable]:
        """Every user whose email matches one of ``user_emails``, ignoring case.

        Keys are compared as values, including addresses containing percent and underscore.
        """
        unique: Final = sorted(frozenset(user_emails))
        pages: Final = tuple(
            [
                await repositories.rows.UserRowsRepository(self.prisma_client).records_by_emails(
                    unique[start : start + IN_LIST_CHUNK_SIZE], use_writer=self._use_writer
                )
                for start in range(0, len(unique), IN_LIST_CHUNK_SIZE)
            ]
        )
        return tuple(self._to_model_list(chain.from_iterable(pages)))

    async def find_by_organization_id(self, organization_id: str) -> list[LiteLLM_UserTable]:
        """Find all users in an organization."""
        return self._to_model_list(
            await repositories.rows.UserRowsRepository(self.prisma_client).records_by_organization_id(
                organization_id, use_writer=self._use_writer
            )
        )

    async def find_by_team_id(self, team_id: str) -> list[LiteLLM_UserTable]:
        """Find all users in a team."""
        return self._to_model_list(
            await repositories.rows.UserRowsRepository(self.prisma_client).records_by_teams_has(
                team_id, use_writer=self._use_writer
            )
        )

    async def find_shadowing_placeholders(
        self, tx: database_transactions.QueryTransaction
    ) -> tuple[SCIMPlaceholder, ...]:
        """Users with no SSO id and no virtual keys whose id is another user's SSO id or email."""
        rows: Final = await repositories.rows.UserRowsRepository(tx).shadowing_placeholders()
        return _PLACEHOLDER_ROWS_ADAPTER.validate_python(rows)

    async def count_billable_users(self) -> int:
        """Number of users that count toward the license seat limit.

        Every user is billable except those SCIM-deactivated
        (metadata.scim_active == false). Rows where scim_active is absent,
        null, or true all count, so seats are counted as total users minus
        the deactivated ones.
        """
        return await repositories.rows.UserRowsRepository(self.prisma_client).billable_users(
            use_writer=self._use_writer
        )

    async def upsert_user(
        self, data: Mapping[str, object], *, allow_existing: bool = True
    ) -> "prisma_models.LiteLLM_UserTable | None":
        """Return the user row, or None when a new free SSO user would exceed capacity."""
        users: Final = repositories.rows.UserRowsRepository(self.prisma_client)
        scope: Final = _FREE_SSO_CREATION.get()
        user_id: Final = data["user_id"]
        if not isinstance(user_id, str):
            raise TypeError("Expected a user id")
        scoped: Final = scope is not None and scope[0] in (None, user_id) and scope[1] is asyncio.current_task()
        if not scoped:
            if not allow_existing:
                return await users.create_user_record(data)
            return await _insert_or_read(users, user_id, data)

        async with database_transactions.transaction(self.prisma_client, mode="read_committed") as transaction:
            locked: Final = repositories.rows.UserRowsRepository(transaction)
            await locked.lock_free_sso_seats()
            existing: Final = await locked.record_by_user_id(user_id)
            if existing is not None:
                return existing
            if await locked.billable_users() >= 5:
                return None
            return await _insert_or_read(locked, user_id, data)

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

        stored: Final = await repositories.rows.UserRowsRepository(self.prisma_client).create_user_record(data)
        model: Final = self._to_model(stored)
        assert model is not None
        return model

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

        if not data:
            return self._to_model(
                await repositories.rows.UserRowsRepository(self.prisma_client).record_by_user_id(
                    user_id, use_writer=True
                )
            )
        return self._to_model(await repositories.rows.UserRowsRepository(self.prisma_client).update_user(user_id, data))

    async def delete_user(self, user_id: str) -> LiteLLM_UserTable | None:
        """Delete a user."""
        return self._to_model(await repositories.rows.UserRowsRepository(self.prisma_client).delete_by_user_id(user_id))

    async def update_spend(self, user_id: str, spend: float) -> LiteLLM_UserTable | None:
        """Update user spend."""
        return self._to_model(
            await repositories.rows.UserRowsRepository(self.prisma_client).update_user(user_id, {"spend": spend})
        )
