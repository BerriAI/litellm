import json
import math
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

from pydantic import TypeAdapter

JSON_FIELDS: Final = ("budget_limits", "metadata", "model_spend", "model_max_budget")
_FLOATS: Final = ("spend", "max_budget", "rollover_credit", "rollover_max_budget")
_INTS: Final = ("max_parallel_requests", "tpm_limit", "rpm_limit")
_LISTS: Final = ("teams", "models", "policies", "allowed_cache_controls")
_UPDATE: Final = TypeAdapter(dict[str, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_TIMES: Final = ("created_at", "updated_at", "last_breach_check_at", "budget_reset_at")
_MATH: Final = ("increment", "decrement", "multiply", "divide", "set")


UPDATE_FIELDS: Final = (
    *JSON_FIELDS,
    *_FLOATS,
    *_INTS,
    *_LISTS,
    *_TIMES,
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
CREATE_FIELDS: Final = ("user_id", *UPDATE_FIELDS)


def _user_number(field: str, value: object) -> float | int:
    from prisma.errors import DataError

    if (
        field in ("rpm_limit", "tpm_limit")
        and isinstance(value, str)
        and (match := re.fullmatch(r"([+-]?)0*([0-9]{1,19})", value))
    ):
        return int(match[1] + match[2])
    if isinstance(value, int) and not isinstance(value, bool) and -(2**63) <= value < 2**63:
        return value
    if isinstance(value, float) and math.isfinite(value):
        if field in _FLOATS:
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


def _user_time(field: str, value: object) -> str | datetime:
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


def _user_operand(field: str, operation: str, value: object) -> object:
    from prisma import Json
    from prisma.errors import DataError, MissingRequiredValueError

    if value is None:
        if operation == "set" and field not in (*_LISTS, *JSON_FIELDS, "spend", "user_id"):
            return None
        raise MissingRequiredValueError({}, message=f"A value is required for {field}")
    if field in _LISTS and operation in ("push", "set"):
        return _user_list(field, operation, value)
    if field in (*_FLOATS, *_INTS) and operation in _MATH:
        return _user_number(field, value)
    if operation != "set":
        raise DataError({}, message=f"Invalid operation for {field}")
    if field in JSON_FIELDS:
        if isinstance(value, str):
            try:
                json.loads(value)
            except ValueError as error:
                raise DataError({}, message=f"Invalid JSON for {field}") from error
            return value
        if isinstance(value, Json):
            return value
    elif field in _TIMES:
        return _user_time(field, value)
    elif field == "password_reset_required":
        if isinstance(value, bool):
            return value
    elif isinstance(value, str):
        return value
    raise DataError({}, message=f"Invalid update for {field}")


def _user_change(field: str, value: object) -> tuple[str, object]:
    from prisma.errors import DataError, FieldNotFoundError

    if field not in UPDATE_FIELDS:
        raise FieldNotFoundError({}, message=f"Unknown user field {field}")
    if not isinstance(value, Mapping):
        return "set", _user_operand(field, "set", value)
    if field in JSON_FIELDS or len(value) != 1:
        raise DataError({}, message=f"Expected a single field operation for {field}")
    ((operation, operand),) = _UPDATE.validate_python(value).items()
    return operation, _user_operand(field, operation, operand)


def custom_changes(changes: Mapping[str, object]) -> tuple[dict[str, object], dict[str, str]]:
    actions: Final = {field: _user_change(field, value) for field, value in changes.items()}
    return (
        {field: value for field, (_, value) in actions.items()},
        {field: op for field, (op, _) in actions.items() if op != "set"},
    )


def _assignment(field: str, value: object, creating: bool) -> object:
    from prisma.errors import FieldNotFoundError

    if field not in CREATE_FIELDS:
        raise FieldNotFoundError({}, message=f"Unknown user field {field}")
    if creating and value is not None:
        if field == "spend" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            raise FieldNotFoundError({}, message="Invalid spend for user creation")
        if field == "user_id" and not isinstance(value, str):
            raise FieldNotFoundError({}, message="Invalid identifier for user creation")
    return _user_operand(field, "set", value)


def assignments(values: Mapping[str, object], *, creating: bool) -> dict[str, object]:
    if creating and "user_id" not in values:
        from prisma.errors import MissingRequiredValueError

        raise MissingRequiredValueError({}, message="A user_id is required for user creation")
    return {field: _assignment(field, value, creating) for field, value in values.items()}
