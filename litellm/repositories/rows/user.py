import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.repositories import directory_values, rust_database
from litellm.repositories.row_values import encode_fields, encode_records
from litellm.rust_bridge._rust import RustUserRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserTable

_USER_JSON: Final = ("budget_limits", "metadata", "model_spend", "model_max_budget")
_USER_FLOATS: Final = ("spend", "max_budget", "rollover_credit", "rollover_max_budget")
_USER_INTS: Final = ("max_parallel_requests", "tpm_limit", "rpm_limit")
_USER_LISTS: Final = ("teams", "models", "policies", "allowed_cache_controls")
_UPDATE: Final = TypeAdapter(dict[str, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_USER_TIMES: Final = ("created_at", "updated_at", "last_breach_check_at", "budget_reset_at")
_USER_MATH: Final = ("increment", "decrement", "multiply", "divide", "set")


_USER_FIELDS: Final = (
    *_USER_JSON,
    *_USER_FLOATS,
    *_USER_INTS,
    *_USER_LISTS,
    *_USER_TIMES,
    "user_alias",
    "team_id",
    "sso_user_id",
    "organization_id",
    "object_permission_id",
    "password",
    "password_reset_required",
    "user_role",
    "user_email",
    "budget_duration",
)


def _user_number(field: str, value: object) -> float | int:
    from prisma.errors import DataError

    if field in ("rpm_limit", "tpm_limit") and isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]{1,19}", value):
        return int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value):
        if field in _USER_FLOATS:
            return value
        if field == "max_parallel_requests":
            return int(value)
    raise DataError({}, message=f"Invalid number for {field}")


def _user_list(field: str, operation: str, value: object) -> tuple[object, ...]:
    from prisma.errors import DataError, MissingRequiredValueError

    if operation == "push" and isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        items: Final = _ITEMS.validate_python(value)
        if None in items:
            raise MissingRequiredValueError({}, message=f"Missing item in {field}")
        if all(isinstance(item, str) for item in items):
            return items
    raise DataError({}, message=f"Invalid list for {field}")


def _user_operand(field: str, operation: str, value: object) -> object:
    from prisma import Json
    from prisma.errors import DataError, MissingRequiredValueError

    if value is None:
        if operation == "set" and field not in (*_USER_LISTS, *_USER_JSON, "spend"):
            return None
        raise MissingRequiredValueError({}, message=f"A value is required for {field}")
    if field in _USER_LISTS and operation in ("push", "set"):
        return _user_list(field, operation, value)
    if field in (*_USER_FLOATS, *_USER_INTS) and operation in _USER_MATH:
        return _user_number(field, value)
    if operation != "set":
        raise DataError({}, message=f"Invalid operation for {field}")
    if field in _USER_JSON:
        if isinstance(value, str):
            try:
                json.loads(value)
            except ValueError as error:
                raise DataError({}, message=f"Invalid JSON for {field}") from error
            return value
        if isinstance(value, Json):
            return value
    elif field in _USER_TIMES:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                parsed: Final = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as error:
                raise DataError({}, message=f"Invalid date for {field}") from error
            if parsed.tzinfo is not None:
                return parsed
    elif field == "password_reset_required":
        if isinstance(value, bool):
            return value
    elif isinstance(value, str):
        return value
    raise DataError({}, message=f"Invalid update for {field}")


def _user_change(field: str, value: object) -> tuple[str, object]:
    from prisma.errors import DataError, FieldNotFoundError

    if field not in _USER_FIELDS:
        raise FieldNotFoundError({}, message=f"Unknown user field {field}")
    if not isinstance(value, Mapping):
        return "set", _user_operand(field, "set", value)
    if field in _USER_JSON or len(value) != 1:
        raise DataError({}, message=f"Expected a single field operation for {field}")
    ((operation, operand),) = _UPDATE.validate_python(value).items()
    return operation, _user_operand(field, operation, operand)


def _user_changes(changes: Mapping[str, object]) -> tuple[dict[str, object], dict[str, str]]:
    actions: Final = {field: _user_change(field, value) for field, value in changes.items()}
    return (
        {field: value for field, (_, value) in actions.items()},
        {field: op for field, (op, _) in actions.items() if op != "set"},
    )


class UserRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustUserRepository, client)

    async def record_by_user_id(self, user_id: str, *, use_writer: bool = False) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await self._repository.record_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def record_by_user_id_with_organization_memberships(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await self._repository.record_by_user_id_with_organization_memberships(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await self._repository.count_records(use_writer=rust_database.read_from_writer(use_writer))

    async def records_by_created_at_desc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await self._repository.records_by_created_at_desc_take_skip(
            take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def records_by_user_id_in(
        self, user_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await self._repository.records_by_user_id_in(
            list(user_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def record_by_user_id_with_object_permission(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await self._repository.record_by_user_id_with_object_permission(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def first_record_by_user_id(self, user_id: str, *, use_writer: bool = False) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await self._repository.first_record_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def first_record_by_user_email(
        self, user_email: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await self._repository.first_record_by_user_email(
            user_email, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def records_by_password_set(self, *, use_writer: bool = False) -> Sequence["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await self._repository.records_by_password_set(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def records_by_user_id_in_and_user_email(
        self, user_id_in: Sequence[str], user_email: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await self._repository.records_by_user_id_in_and_user_email(
            list(user_id_in), user_email, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def update_password_by_user_id(self, user_id: str, password: str | None) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.update_password_by_user_id(user_id, password)
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def update_rows_metadata_by_user_id(self, user_id: str, metadata: str) -> int:
        return await self._repository.update_rows_metadata_by_user_id(user_id, metadata)

    async def update_user_role_by_user_id(self, user_id: str, user_role: str | None) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.update_user_role_by_user_id(user_id, user_role)
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def update_rows_budget_reset_at_and_spend_by_user_id(
        self, user_id: str, budget_reset_at: datetime | None, spend: float
    ) -> int:
        return await self._repository.update_rows_budget_reset_at_and_spend_by_user_id(
            user_id, rust_database.utc(budget_reset_at) if budget_reset_at is not None else None, spend
        )

    async def chat_user(self, user_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.chat_user(user_id)
        return rust_database.raw_rows(stored)

    async def gateway_user_page(
        self, cursor: str | None, page_size: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.gateway_user_page(
            cursor, page_size, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def scim_users(
        self, field: str | None, value: str | None, take: int, skip: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.scim_users(
            field, value, take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def count_scim_users(self, field: str | None, value: str | None, *, use_writer: bool = False) -> int:
        return await self._repository.count_scim_users(
            field, value, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def insert_inviter(self, values: Mapping[str, object]) -> "LiteLLM_UserTable":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.insert_inviter(encode_fields(values, ("user_id",)))
        return LiteLLM_UserTable.model_validate_json(stored)

    async def lock_user_allowlists(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_user_allowlists(model_name)
        return rust_database.raw_rows(stored)

    async def increment_spend(self, user_id: str, cost: float) -> int:
        return await self._repository.increment_spend(user_id, cost)

    async def records_by_email_insensitive(
        self, email: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.records_by_email_insensitive(
            email, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def window_limits_page(
        self, cursor: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.window_limits_page(
            cursor, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def current_window_limits(self, row_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.current_window_limits(row_id)
        return rust_database.raw_rows(stored)

    async def compare_window_limits(self, row_id: str, expected_json: str, updated_json: str) -> int:
        return await self._repository.compare_window_limits(row_id, expected_json, updated_json)

    async def reset_spend_page(self, rows: str, guarded: bool) -> int:
        return await self._repository.reset_spend_page(rows, guarded)

    async def lock_artifact_owner(self, user_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_artifact_owner(user_id)
        return rust_database.raw_rows(stored)

    async def invitable_users(
        self, user_ids: Sequence[str], within_own_orgs: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.invitable_users(list(user_ids), within_own_orgs)
        return rust_database.raw_rows(stored)

    async def match_invitee(
        self, search: str, within_own_orgs: str | None, exclude_user: str, take: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.match_invitee(search, within_own_orgs, exclude_user, take)
        return rust_database.raw_rows(stored)

    async def suggest_invitees(
        self, search: str, within_own_orgs: str | None, exclude_user: str, take: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.suggest_invitees(search, within_own_orgs, exclude_user, take)
        return rust_database.raw_rows(stored)

    async def member_addresses(
        self, user_ids: Sequence[str], *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.member_addresses(
            list(user_ids), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def set_onboarding_password(self, user_id: str, hashed: str) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.set_onboarding_password(user_id, hashed)
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def billable_users(self, *, use_writer: bool = False) -> int:
        return await self._repository.billable_users(use_writer=rust_database.read_from_writer(use_writer))

    async def records_by_emails(
        self, emails: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.records_by_emails(
            list(emails), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def record_by_sso_user_id(self, sso_user_id: str, *, use_writer: bool = False) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.record_by_sso_user_id(
            sso_user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def shadowing_placeholders(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.shadowing_placeholders()
        return rust_database.raw_rows(stored)

    async def create_user_record(self, values: Mapping[str, object]) -> "LiteLLM_UserTable":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.create_user_record(
            encode_fields(
                values,
                (
                    "rollover_max_budget",
                    "rollover_credit",
                    "budget_limits",
                    "user_id",
                    "user_alias",
                    "team_id",
                    "sso_user_id",
                    "organization_id",
                    "object_permission_id",
                    "password",
                    "password_reset_required",
                    "last_breach_check_at",
                    "teams",
                    "user_role",
                    "max_budget",
                    "spend",
                    "user_email",
                    "models",
                    "metadata",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "policies",
                    "model_spend",
                    "model_max_budget",
                    "created_at",
                    "updated_at",
                ),
                ("budget_limits", "metadata", "model_spend", "model_max_budget"),
            )
        )
        return LiteLLM_UserTable.model_validate_json(stored)

    async def insert_user_if_new(self, values: Mapping[str, object]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.insert_user_if_new(
            encode_fields(
                values,
                (
                    "rollover_max_budget",
                    "rollover_credit",
                    "budget_limits",
                    "user_id",
                    "user_alias",
                    "team_id",
                    "sso_user_id",
                    "organization_id",
                    "object_permission_id",
                    "password",
                    "password_reset_required",
                    "last_breach_check_at",
                    "teams",
                    "user_role",
                    "max_budget",
                    "spend",
                    "user_email",
                    "models",
                    "metadata",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "policies",
                    "model_spend",
                    "model_max_budget",
                    "created_at",
                    "updated_at",
                ),
                ("budget_limits", "metadata", "model_spend", "model_max_budget"),
            )
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def lock_free_sso_seats(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_free_sso_seats()
        return rust_database.raw_rows(stored)

    async def record_by_sso_user_id_with_organization_memberships(
        self, sso_user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.record_by_sso_user_id_with_organization_memberships(
            sso_user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def matching_users(
        self, criteria: Mapping[str, object], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.matching_users(
            encode_fields(
                criteria,
                (
                    "rollover_max_budget",
                    "rollover_credit",
                    "budget_limits",
                    "user_id",
                    "user_alias",
                    "team_id",
                    "sso_user_id",
                    "organization_id",
                    "object_permission_id",
                    "password",
                    "password_reset_required",
                    "last_breach_check_at",
                    "teams",
                    "user_role",
                    "max_budget",
                    "spend",
                    "user_email",
                    "models",
                    "metadata",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "policies",
                    "model_spend",
                    "model_max_budget",
                    "created_at",
                    "updated_at",
                ),
            ),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def records_by_user_email(
        self, user_email: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.records_by_user_email(
            user_email, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def due_for_reset(
        self, reset_at: datetime, take: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.due_for_reset(
            rust_database.utc(reset_at), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def users_and_key_aliases(
        self, take: int | None, skip: int | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.users_and_key_aliases(
            take, skip, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(
            stored,
            timestamp_columns=("last_breach_check_at", "budget_reset_at", "created_at", "updated_at"),
            float_columns=("rollover_max_budget", "rollover_credit", "max_budget", "spend"),
        )

    async def first_matching_record(
        self, criteria: Mapping[str, object], *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.first_matching_record(
            encode_fields(
                criteria,
                (
                    "rollover_max_budget",
                    "rollover_credit",
                    "budget_limits",
                    "user_id",
                    "user_alias",
                    "team_id",
                    "sso_user_id",
                    "organization_id",
                    "object_permission_id",
                    "password",
                    "password_reset_required",
                    "last_breach_check_at",
                    "teams",
                    "user_role",
                    "max_budget",
                    "spend",
                    "user_email",
                    "models",
                    "metadata",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "policies",
                    "model_spend",
                    "model_max_budget",
                    "created_at",
                    "updated_at",
                ),
            ),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def upsert_user(
        self,
        insert_values: Mapping[str, object],
        changes: Mapping[str, object],
        *,
        custom_update: bool = False,
    ) -> "LiteLLM_UserTable":
        from prisma.models import LiteLLM_UserTable

        values, operations = _user_changes(changes) if custom_update else (changes, {})
        stored: Final = await self._repository.upsert_user(
            encode_fields(insert_values, ("user_id", *_USER_FIELDS), _USER_JSON),
            encode_fields(values, _USER_FIELDS, _USER_JSON),
            operations,
        )
        return LiteLLM_UserTable.model_validate_json(stored)

    async def login_by_email(self, email: str, *, use_writer: bool = False) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.login_by_email(
            email, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def note_breach_check(self, user_id: str, changes: Mapping[str, object]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.note_breach_check(
            user_id, encode_fields(changes, ("last_breach_check_at", "password_reset_required"))
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def replace_password(self, user_id: str, changes: Mapping[str, object]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.replace_password(
            user_id, encode_fields(changes, ("password", "password_reset_required", "last_breach_check_at"))
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def refresh_sso_profile(self, user_id: str, changes: Mapping[str, object]) -> int:
        return await self._repository.refresh_sso_profile(
            user_id, encode_fields(changes, ("user_email", "user_alias", "user_role"))
        )

    async def refresh_if_subject_matches(self, user_id: str, changes: Mapping[str, object], subject: str | None) -> int:
        return await self._repository.refresh_if_subject_matches(
            user_id, encode_fields(changes, ("user_email", "user_alias", "user_role", "sso_user_id")), subject
        )

    async def records_by_sso_user_id_in(
        self, identities: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.records_by_sso_user_id_in(
            list(identities), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def count_listed_users(self, criteria: Mapping[str, object], *, use_writer: bool = False) -> int:
        return await self._repository.count_listed_users(
            directory_values.filter_json(criteria, "user"), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def listed_users(
        self,
        criteria: Mapping[str, object],
        ordering: directory_values.Order,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.listed_users(
            directory_values.filter_json(criteria, "user"),
            directory_values.order_values(ordering),
            take,
            skip,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def sorted_user_ids(
        self,
        role: str | None,
        ids: Sequence[str] | None,
        user_email: str | None,
        team: str | None,
        all_subjects: bool,
        sso_ids: Sequence[str],
        org_ids: Sequence[str],
        search: str | None,
        take: int,
        skip: int,
        excluded_team: str,
        sort_key: str,
        *,
        use_writer: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.sorted_user_ids(
            (role, list(ids) if ids is not None else None, user_email),
            (team, all_subjects, list(sso_ids), list(org_ids)),
            (search, take, skip),
            (excluded_team, sort_key),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def lock_all_users(self) -> None:
        await self._repository.lock_all_users()

    async def patch_all_users(self, changes: Mapping[str, object]) -> int:
        return await self._repository.patch_all_users(
            encode_fields(
                changes,
                (
                    "user_alias",
                    "team_id",
                    "user_role",
                    "max_budget",
                    "spend",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "rollover_max_budget",
                    "rollover_credit",
                    "models",
                    "allowed_cache_controls",
                    "policies",
                    "model_max_budget",
                    "metadata",
                ),
                ("model_max_budget", "metadata"),
            )
        )

    async def patch_user_windows(self, user_ids: Sequence[str], changes: Mapping[str, object]) -> int:
        return await self._repository.patch_user_windows(
            list(user_ids),
            encode_fields(
                changes, ("max_budget", "budget_duration", "budget_reset_at", "budget_limits"), ("budget_limits",)
            ),
        )

    async def patch_scim_user(self, user_id: str, changes: Mapping[str, object]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.patch_scim_user(
            user_id,
            encode_fields(changes, ("user_alias", "user_email", "user_role", "sso_user_id", "metadata"), ("metadata",)),
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def scim_identities(
        self, ids: Sequence[str], subjects: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.scim_identities(
            list(ids), list(subjects), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def scim_member_candidates(
        self, subject: str, take: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.scim_member_candidates(
            subject, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def lock_roster_users(self, user_ids: Sequence[str]) -> None:
        await self._repository.lock_roster_users(list(user_ids))

    async def set_scim_roles(self, role: str, user_ids: Sequence[str]) -> int:
        return await self._repository.set_scim_roles(role, list(user_ids))

    async def lock_deleted_team_members(self, team_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_deleted_team_members(list(team_ids))
        return rust_database.raw_rows(stored)

    async def strip_deleted_teams(self, team_ids: Sequence[str]) -> int:
        return await self._repository.strip_deleted_teams(list(team_ids))

    async def missing_team(
        self, user_ids: Sequence[str], team_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.missing_team(
            list(user_ids), team_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def append_team_if_missing(self, user_ids: Sequence[str], team_id: str) -> int:
        return await self._repository.append_team_if_missing(list(user_ids), team_id)

    async def detach_team(self, team_id: str, user_ids: Sequence[str]) -> int:
        return await self._repository.detach_team(team_id, list(user_ids))

    async def delete_rows_by_user_id_in(self, user_ids: Sequence[str]) -> int:
        return await self._repository.delete_rows_by_user_id_in(list(user_ids))

    async def users_by_ids_or_exact_emails(
        self, user_ids: Sequence[str], emails: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.users_by_ids_or_exact_emails(
            list(user_ids), list(emails), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def users_by_exact_emails(
        self, emails: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.users_by_exact_emails(
            list(emails), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def lock_new_user_ids(self, user_ids: Sequence[str]) -> None:
        await self._repository.lock_new_user_ids(list(user_ids))

    async def set_teams(self, user_id: str, teams: Sequence[str]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.set_teams(user_id, list(teams))
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def create_users(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.create_users(
            encode_records(
                rows,
                (
                    "user_id",
                    "user_email",
                    "user_alias",
                    "user_role",
                    "team_id",
                    "max_budget",
                    "spend",
                    "models",
                    "metadata",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "sso_user_id",
                    "object_permission_id",
                    "teams",
                    "model_max_budget",
                ),
                ("metadata", "model_max_budget"),
            )
        )

    async def update_uncapped_user(self, user_id: str, changes: Mapping[str, object]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.update_uncapped_user(
            user_id,
            encode_fields(
                changes,
                (
                    "rollover_max_budget",
                    "rollover_credit",
                    "budget_limits",
                    "user_alias",
                    "team_id",
                    "sso_user_id",
                    "organization_id",
                    "object_permission_id",
                    "password",
                    "password_reset_required",
                    "last_breach_check_at",
                    "teams",
                    "user_role",
                    "max_budget",
                    "spend",
                    "user_email",
                    "models",
                    "metadata",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "budget_reset_at",
                    "allowed_cache_controls",
                    "policies",
                    "model_spend",
                    "model_max_budget",
                    "created_at",
                    "updated_at",
                ),
                ("budget_limits", "metadata", "model_spend", "model_max_budget"),
            ),
        )
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def lock_user_rollover(self, user_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_user_rollover(user_id)
        return rust_database.raw_rows(stored)

    async def lock_user_window_settings(self, row_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_user_window_settings(row_id)
        return rust_database.raw_rows(stored, timestamp_columns=("budget_reset_at",))

    async def records_by_teams_has(self, teams_has: str, *, use_writer: bool = False) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.records_by_teams_has(
            teams_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def records_by_organization_id(
        self, organization_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_UserTable]":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.records_by_organization_id(
            organization_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in stored]

    async def delete_by_user_id(self, user_id: str) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.delete_by_user_id(user_id)
        return rust_database.decode(LiteLLM_UserTable, stored)

    async def update_user(self, user_id: str, changes: Mapping[str, object]) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        stored: Final = await self._repository.update_user(
            user_id,
            encode_fields(
                changes,
                (
                    "allowed_cache_controls",
                    "budget_duration",
                    "max_budget",
                    "max_parallel_requests",
                    "metadata",
                    "models",
                    "object_permission_id",
                    "organization_id",
                    "password",
                    "policies",
                    "rpm_limit",
                    "spend",
                    "sso_user_id",
                    "team_id",
                    "teams",
                    "tpm_limit",
                    "user_alias",
                    "user_email",
                    "user_role",
                ),
                ("metadata",),
            ),
        )
        return rust_database.decode(LiteLLM_UserTable, stored)
