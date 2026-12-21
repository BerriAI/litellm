from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic_core import PydanticCustomError

# The message of a validation error of this type is shown to the caller.
EXPLAINED: Final = "explained"

RefusalCode: TypeAlias = Literal[
    "invalid_field",
    "forbidden_field",
    "invalid_body",
    "invalid_note",
    "invalid_page",
    "read_only_agent",
    "membership_required",
    "agent_not_allowed",
    "wrong_actor",
    "forbidden",
    "not_found",
    "already_decided",
    "invalid_source",
    "name_conflict",
    "retry_transaction",
    "review_required",
    "save_conflict",
    "stale_version",
    "team_changed",
    "unreadable_version",
    "config_too_large",
    "history_key_unavailable",
    "access_unavailable",
    "membership_unavailable",
    "store_unavailable",
]
_STATUS: Final[Mapping[RefusalCode, int]] = MappingProxyType(
    {
        "invalid_field": 400,
        "forbidden_field": 400,
        "invalid_body": 400,
        "invalid_note": 400,
        "invalid_page": 400,
        "read_only_agent": 400,
        "membership_required": 403,
        "agent_not_allowed": 403,
        "wrong_actor": 403,
        "forbidden": 403,
        "not_found": 404,
        "already_decided": 409,
        "invalid_source": 409,
        "name_conflict": 409,
        "retry_transaction": 409,
        "review_required": 409,
        "save_conflict": 409,
        "stale_version": 409,
        "team_changed": 409,
        "unreadable_version": 409,
        "config_too_large": 413,
        "history_key_unavailable": 500,
        "access_unavailable": 503,
        "membership_unavailable": 503,
        "store_unavailable": 503,
    }
)


@dataclass(frozen=True, slots=True)
class Refused:
    """Why a change was not made. Nothing was written, unless ``store_unavailable`` hides a commit nobody confirmed."""

    code: RefusalCode
    message: str
    field: str | None = None
    current_version: int | None = None

    @property
    def status(self) -> int:
        return _STATUS[self.code]

    @property
    def detail(self) -> Mapping[str, object]:
        optional: Final = {"field": self.field, "current_version": self.current_version}
        return {
            "code": self.code,
            "message": self.message,
            **{name: value for name, value in optional.items() if value is not None},
        }


def stale(current_version: int | None) -> Refused:
    return Refused(
        "stale_version", "This agent changed. Reload it and review the changes.", current_version=current_version
    )


def explain(message: str) -> PydanticCustomError:
    return PydanticCustomError(EXPLAINED, "{reason}", {"reason": message})


def storable(value: str) -> str:
    """Postgres cannot store a NUL character, so a request that holds one is a mistake and not an outage."""
    if "\x00" in value:
        raise explain("Remove the NUL character.")
    return value
