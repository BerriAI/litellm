import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

_UPDATE: Final = TypeAdapter(dict[str, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_MATH: Final = ("increment", "decrement", "multiply", "divide", "set")


@dataclass(frozen=True, slots=True)
class WriteFields:
    identity: str
    text: tuple[str, ...]
    floats: tuple[str, ...]
    integers: tuple[str, ...]
    bigints: tuple[str, ...]
    flags: tuple[str, ...]
    times: tuple[str, ...]
    arrays: tuple[str, ...]
    json_fields: tuple[str, ...]
    required: tuple[str, ...]

    @property
    def update_fields(self) -> tuple[str, ...]:
        return (
            *self.text,
            *self.floats,
            *self.integers,
            *self.bigints,
            *self.flags,
            *self.times,
            *self.arrays,
            *self.json_fields,
        )

    @property
    def create_fields(self) -> tuple[str, ...]:
        return (self.identity, *self.update_fields)

    def assignments(self, values: Mapping[str, object], *, creating: bool) -> dict[str, object]:
        from prisma.errors import FieldNotFoundError, MissingRequiredValueError

        if creating and self.identity not in values:
            raise MissingRequiredValueError({}, message=f"A value is required for {self.identity}")
        unknown: Final = frozenset(values).difference(self.create_fields)
        if unknown:
            raise FieldNotFoundError({}, message=f"Unknown field {min(unknown)}")
        return {field: self._assignment(field, value, creating) for field, value in values.items()}

    def patch(self, selector: str, create: Mapping[str, object], changes: Mapping[str, object]) -> Mapping[str, object]:
        if create[self.identity] != selector or changes.get(self.identity, selector) != selector:
            from prisma.errors import DataError

            raise DataError({}, message=f"Conflicting values for {self.identity}")
        return {field: value for field, value in changes.items() if field != self.identity}

    def _assignment(self, field: str, value: object, creating: bool) -> object:
        from prisma.errors import DataError, FieldNotFoundError

        try:
            return _operand(self, field, "set", value)
        except DataError as error:
            if not creating or value is None or field not in self.required:
                raise
            if field in self.floats and isinstance(value, (int, float)) and not isinstance(value, bool):
                raise
            raise FieldNotFoundError({}, message=f"Invalid value for {field} on creation") from error


USER: Final = WriteFields(
    identity="user_id",
    text=(
        "user_alias",
        "team_id",
        "sso_user_id",
        "organization_id",
        "object_permission_id",
        "password",
        "user_role",
        "user_email",
        "budget_duration",
    ),
    floats=("rollover_max_budget", "rollover_credit", "max_budget", "spend"),
    integers=("max_parallel_requests",),
    bigints=("tpm_limit", "rpm_limit"),
    flags=("password_reset_required",),
    times=("last_breach_check_at", "budget_reset_at", "created_at", "updated_at"),
    arrays=("teams", "models", "allowed_cache_controls", "policies"),
    json_fields=("budget_limits", "metadata", "model_spend", "model_max_budget"),
    required=("user_id", "spend"),
)

KEY: Final = WriteFields(
    identity="token",
    text=(
        "key_id",
        "key_name",
        "key_alias",
        "user_id",
        "team_id",
        "agent_id",
        "project_id",
        "budget_duration",
        "key_type",
        "budget_id",
        "organization_id",
        "object_permission_id",
        "created_by",
        "updated_by",
        "rotation_interval",
    ),
    floats=("spend", "total_spend", "max_budget"),
    integers=("max_parallel_requests", "rotation_count"),
    bigints=("tpm_limit", "rpm_limit", "tpd_limit"),
    flags=("soft_budget_cooldown", "blocked", "auto_rotate"),
    times=(
        "expires",
        "budget_reset_at",
        "created_at",
        "updated_at",
        "settings_updated_at",
        "last_active",
        "last_rotation_at",
        "key_rotation_at",
    ),
    arrays=("models", "allowed_cache_controls", "allowed_routes", "allowed_ips", "policies", "access_group_ids"),
    json_fields=(
        "aliases",
        "config",
        "router_settings",
        "permissions",
        "metadata",
        "model_spend",
        "model_max_budget",
        "budget_fallbacks",
        "budget_limits",
    ),
    required=("token", "soft_budget_cooldown", "spend", "total_spend"),
)

TEAM: Final = WriteFields(
    identity="team_id",
    text=("team_alias", "organization_id", "object_permission_id", "budget_duration"),
    floats=("max_budget", "soft_budget", "spend"),
    integers=("max_parallel_requests", "model_id"),
    bigints=("tpm_limit", "rpm_limit", "tpd_limit"),
    flags=("blocked", "allow_team_guardrail_config"),
    times=("budget_reset_at", "created_at", "updated_at"),
    arrays=(
        "admins",
        "members",
        "models",
        "team_member_permissions",
        "access_group_ids",
        "policies",
        "default_team_member_models",
    ),
    json_fields=(
        "members_with_roles",
        "metadata",
        "model_spend",
        "model_max_budget",
        "router_settings",
        "budget_limits",
    ),
    required=("team_id", "spend", "blocked", "created_at", "updated_at", "allow_team_guardrail_config"),
)


BATCH_FIELDS: Final = MappingProxyType({"team": TEAM, "user": USER})


def team_assignments(values: Mapping[str, object], *, creating: bool) -> dict[str, object]:
    roles: Final = values.get("members_with_roles")
    payload: Final = {**values, "members_with_roles": json.dumps(roles)} if isinstance(roles, list) else values
    return TEAM.assignments(payload, creating=creating)


def _number(columns: WriteFields, field: str, value: object) -> float | int:
    from prisma.errors import DataError

    if (
        field in columns.bigints
        and isinstance(value, str)
        and (match := re.fullmatch(r"([+-]?)0*([0-9]{1,19})", value))
    ):
        return int(match[1] + match[2])
    if isinstance(value, int) and not isinstance(value, bool) and -(2**63) <= value < 2**63:
        return value
    if isinstance(value, float) and math.isfinite(value):
        if field in columns.floats:
            return value
        if field in columns.integers:
            return int(value)
    raise DataError({}, message=f"Invalid number for {field}")


def _text_list(field: str, operation: str, value: object) -> tuple[object, ...]:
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


def _time(field: str, value: object) -> str | datetime:
    from prisma.errors import DataError

    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:[zZ]|[+-][0-9]{2}:[0-5][0-9])",
        value,
    ):
        try:
            parsed: Final = datetime.fromisoformat(value.upper().replace("Z", "+00:00"))
            return parsed.astimezone(timezone.utc).replace(tzinfo=None).isoformat()
        except (ValueError, OverflowError) as error:
            raise DataError({}, message=f"Invalid date for {field}") from error
    raise DataError({}, message=f"Invalid date for {field}")


def _operand(columns: WriteFields, field: str, operation: str, value: object) -> object:
    from prisma import Json
    from prisma.errors import DataError, MissingRequiredValueError

    if value is None:
        if operation == "set" and field not in (*columns.arrays, *columns.json_fields, *columns.required):
            return None
        raise MissingRequiredValueError({}, message=f"A value is required for {field}")
    if field in columns.arrays and operation in ("push", "set"):
        return _text_list(field, operation, value)
    if field in (*columns.floats, *columns.integers, *columns.bigints) and operation in _MATH:
        return _number(columns, field, value)
    if operation != "set":
        raise DataError({}, message=f"Invalid operation for {field}")
    if field in columns.json_fields:
        if isinstance(value, str):
            try:
                json.loads(value)
            except ValueError as error:
                raise DataError({}, message=f"Invalid JSON for {field}") from error
            return value
        if isinstance(value, Json):
            return value
    elif field in columns.times:
        return _time(field, value)
    elif field in columns.flags:
        if isinstance(value, bool):
            return value
    elif isinstance(value, str):
        return value
    raise DataError({}, message=f"Invalid update for {field}")


def _user_change(field: str, value: object) -> tuple[str, object]:
    from prisma.errors import DataError, FieldNotFoundError

    if field not in USER.update_fields:
        raise FieldNotFoundError({}, message=f"Unknown user field {field}")
    if not isinstance(value, Mapping):
        return "set", _operand(USER, field, "set", value)
    if field in USER.json_fields or len(value) != 1:
        raise DataError({}, message=f"Expected a single field operation for {field}")
    ((operation, operand),) = _UPDATE.validate_python(value).items()
    return operation, _operand(USER, field, operation, operand)


def custom_user_changes(changes: Mapping[str, object]) -> tuple[dict[str, object], dict[str, str]]:
    actions: Final = {field: _user_change(field, value) for field, value in changes.items()}
    return (
        {field: value for field, (_, value) in actions.items()},
        {field: op for field, (op, _) in actions.items() if op != "set"},
    )
