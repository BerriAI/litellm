"""What a personal access token may do, and on whose behalf."""

from collections.abc import Iterable
from enum import Enum
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError


class GrantAction(str, Enum):
    INFERENCE_INVOKE = "inference.invoke"
    MODELS_READ = "models.read"
    USAGE_READ = "usage.read"


class UserTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str


class Grant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: GrantAction
    target: UserTarget


_GRANTS: Final = TypeAdapter(tuple[Grant, ...])
_STORED: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def store_grants(grants: Iterable[Grant]) -> JsonValue:
    """The JSON `parse_grants` reads back."""
    return _STORED.validate_python(_GRANTS.dump_python(tuple(grants), mode="json"))


def parse_grants(stored: object) -> tuple[Grant, ...]:
    """Grants as they were stored. One that no longer parses voids them all, so a token never keeps a partial set."""
    try:
        return _GRANTS.validate_python(stored)
    except ValidationError:
        return ()
