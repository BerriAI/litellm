"""Secret managers with a name, beside the one that ``key_management_system`` sets for the whole proxy."""

from typing import Annotated, Final, Literal, TypeAlias
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, StringConstraints

DEFAULT_MANAGER: Final = "default"
RESERVED_NAMES: Final = frozenset((DEFAULT_MANAGER, "user"))

SecretManagerName: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


def _not_reserved(value: str) -> str:
    if value in RESERVED_NAMES:
        raise ValueError(f"{value} already means something else as the source of a service")
    return value


def _checked_url(value: str) -> str:
    parts: Final = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("url has to be the http or https address of the 1Password Connect server")
    if any((parts.username, parts.password, parts.query, parts.fragment)):
        raise ValueError("url can't carry a login, a query, or a fragment")
    return value.rstrip("/")


def _checked_prefix(value: str) -> str:
    if not value.endswith("/") or value.startswith("/"):
        raise ValueError("a prefix is a vault and a slash, like ops/, or a vault, an item, and a slash")
    return value


class OnePasswordConnectSettings(BaseModel):
    """A 1Password Connect server. A service names a secret in it as ``vault/item/field``."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: Annotated[SecretManagerName, AfterValidator(_not_reserved)] = Field(
        description="What a service writes as its `source`"
    )
    type: Literal["onepassword_connect"]
    url: Annotated[str, AfterValidator(_checked_url)]
    token: Annotated[SecretStr, Field(min_length=1)] = Field(description="An access token of the Connect server")
    prefixes: tuple[Annotated[str, AfterValidator(_checked_prefix)], ...] = Field(
        min_length=1, description="Where the keys of services may be stored, like `ops/` for everything in that vault"
    )


NamedSecretManager: TypeAlias = OnePasswordConnectSettings
