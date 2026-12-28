"""Secret managers with a name, beside the one that ``key_management_system`` sets for the whole proxy."""

from collections.abc import Mapping
from typing import Annotated, Final, TypeAlias

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, SecretStr, StringConstraints

from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

DEFAULT_MANAGER: Final = "default"
RESERVED_NAMES: Final = frozenset((DEFAULT_MANAGER, "user"))

SecretManagerName: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


def _not_reserved(value: str) -> str:
    if value in RESERVED_NAMES:
        raise ValueError(f"{value} already means something else as the source of a service")
    return value


def _known_settings(value: object) -> object:
    unknown: Final = value.keys() - KeyManagementSettings.model_fields.keys() if isinstance(value, Mapping) else ()
    if unknown:
        raise ValueError(f"key_management_settings has no {', '.join(sorted(map(str, unknown)))}")
    return value


class NamedSecretManager(BaseModel):
    """Any secret manager LiteLLM supports, set up like the proxy's own one."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: Annotated[SecretManagerName, AfterValidator(_not_reserved)] = Field(
        description="What a service writes as its `source`"
    )
    key_management_system: KeyManagementSystem = Field(description="Same values as in `general_settings`")
    key_management_settings: Annotated[KeyManagementSettings, BeforeValidator(_known_settings)] = Field(
        default_factory=KeyManagementSettings, description="Same settings as in `general_settings`"
    )
    environment: Mapping[str, SecretStr] = Field(
        default_factory=dict,
        description="Values for the environment variables this kind of manager is set up with, like `HCP_VAULT_ADDR`. "
        "When there are any, the ones of the proxy are not used, so no login is sent to the wrong manager",
    )
    prefixes: tuple[Annotated[str, StringConstraints(min_length=1)], ...] = Field(
        min_length=1,
        description="Where the keys of services may be stored. End one with `/` to mean just that folder or vault",
    )
