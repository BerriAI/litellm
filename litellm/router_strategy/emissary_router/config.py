from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

EMISSARY_DEFAULT_API_BASE: Final = "https://api.withemissary.com"
_ENV_PREFIX: Final = "os.environ/"


class EmissaryModelMapping(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    label: str = Field(min_length=1)
    model_group: str = Field(min_length=1)
    effort_routing: bool = False


class EmissaryRouterConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    router_model: str = Field(min_length=1)
    models: tuple[EmissaryModelMapping, ...] = Field(min_length=1)
    default: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)
    is_zdr: bool = True
    timeout_ms: int = Field(default=3000, ge=1)
    circuit_breaker_enabled: bool = True
    circuit_breaker_cooldown_seconds: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def validate_models(self) -> EmissaryRouterConfig:
        labels: Final = tuple(mapping.label for mapping in self.models)
        groups: Final = tuple(mapping.model_group for mapping in self.models)
        if len(set(labels)) != len(labels):
            raise ValueError("Emissary model labels must be unique")
        if len(set(groups)) != len(groups):
            raise ValueError("Emissary model groups must be unique")
        if any(group.startswith("auto_router/") for group in groups):
            raise ValueError("Emissary targets must be concrete model groups, not auto-router markers")
        if self.default not in labels:
            raise ValueError("default must be one of the mapped model labels")
        return self

    @property
    def group_by_label(self) -> Mapping[str, str]:
        return MappingProxyType({mapping.label: mapping.model_group for mapping in self.models})

    @property
    def label_by_group(self) -> Mapping[str, str]:
        return MappingProxyType({mapping.model_group: mapping.label for mapping in self.models})

    @property
    def default_group(self) -> str:
        return self.group_by_label[self.default]


@dataclass(frozen=True, slots=True)
class EmissaryConnection:
    api_key: str = field(repr=False)
    api_base: str


@dataclass(frozen=True, slots=True)
class EmissaryConnectionError:
    reason: Literal["missing_api_key"]


def _resolve(value: str | None, fallback_env_name: str | None, env: Callable[[str], str | None]) -> str | None:
    resolved: Final = env(value.removeprefix(_ENV_PREFIX)) if value and value.startswith(_ENV_PREFIX) else value
    if resolved or fallback_env_name is None:
        return (resolved or "").strip() or None
    return (env(fallback_env_name) or "").strip() or None


def resolve_emissary_connection(
    api_key: str | None,
    api_base: str | None,
    env: Callable[[str], str | None] | None = None,
) -> EmissaryConnection | EmissaryConnectionError:
    from litellm.secret_managers.main import get_secret_str

    read_secret: Final = env if env is not None else get_secret_str
    base_given: Final = bool(api_base and api_base.strip())
    key: Final = _resolve(api_key, None if base_given else "EMISSARY_API_KEY", read_secret)
    if key is None:
        return EmissaryConnectionError("missing_api_key")
    base: Final = _resolve(api_base, "EMISSARY_API_BASE", read_secret) or EMISSARY_DEFAULT_API_BASE
    return EmissaryConnection(key, base.rstrip("/"))


def validate_emissary_config_write(config: Mapping[str, object] | None) -> str | None:
    if config is None:
        return None
    try:
        EmissaryRouterConfig.model_validate(config)
    except ValidationError as error:
        return f"Invalid emissary_router_config: {error}"
    return None
