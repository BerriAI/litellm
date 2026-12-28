"""An API that agent sessions reach through LiteLLM, which adds the key on the way."""

import re
from typing import Annotated, Final, Literal, TypeAlias
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

SERVICE_PATH_PREFIX: Final = "/apis"
SERVICES_ROUTE: Final = "/v1/services"
SERVICE_HOST_HEADER: Final = "x-litellm-service-host"

_LOCAL_HOSTS: Final = frozenset(("localhost", "127.0.0.1", "::1"))
_HOST: Final = re.compile(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::\d{1,5})?")
_UNCLEAR_SEGMENT: Final = re.compile(r"(?:^|/)\.{1,2}(?:/|$)")

ServiceName: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
ServiceMethod: TypeAlias = Literal["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
PlacedName: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$", max_length=128)]


def _checked_url(value: str) -> str:
    parts: Final = urlsplit(value)
    if any((parts.username, parts.password, parts.query, parts.fragment)) or "@" in parts.netloc:
        raise ValueError("url can't carry a login, a query, or a fragment")
    if _HOST.fullmatch(parts.netloc) is None or not value.isascii():
        raise ValueError("url needs a plain host name")
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS):
        raise ValueError("url has to be https, so the key is never sent in the clear")
    if _UNCLEAR_SEGMENT.search(parts.path) or "//" in parts.path or "%" in parts.path:
        raise ValueError("url has an unclear path")
    return value.rstrip("/")


def _checked_host(value: str) -> str:
    if _HOST.fullmatch(value) is None:
        raise ValueError("an extra host is a host name with an optional port, like uploads.example.com")
    return value.lower()


def _checked_pattern(value: str) -> str:
    if not value.startswith("/") or not value.isascii() or any(mark in value for mark in "?#%;\\"):
        raise ValueError("a path rule starts with / and is written without a query or percent escapes")
    if _UNCLEAR_SEGMENT.search(value) or "//" in value:
        raise ValueError("a path rule can't contain . or .. segments, or an empty one")
    return value


def _checked_ref(value: str) -> str:
    if _UNCLEAR_SEGMENT.search(value) or not value.isprintable() or any(mark in value for mark in "?#%\\"):
        raise ValueError("ref is not a plain secret name")
    return value


SecretRef: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=512), AfterValidator(_checked_ref)]


class HeaderPlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    place: Literal["header"] = Field(alias="in")
    name: PlacedName
    prefix: str | None = Field(default=None, description="Written before the key with a space, like Bearer")
    ref: SecretRef


class BasicPlacement(BaseModel):
    """HTTP basic auth. Without a ``username`` the secret is ``user:password``, or a user name with no password."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    place: Literal["basic"] = Field(alias="in")
    username: Annotated[str, StringConstraints(pattern=r"^[^:\x00-\x1f\x7f]+$")] | None = None
    ref: SecretRef


class QueryPlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    place: Literal["query"] = Field(alias="in")
    name: PlacedName
    ref: SecretRef


Placement: TypeAlias = Annotated[HeaderPlacement | BasicPlacement | QueryPlacement, Field(discriminator="place")]


class ServiceRule(BaseModel):
    """Requests a session may send. ``*`` stands for one path segment, or for everything below when it comes last."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    methods: tuple[ServiceMethod, ...] = Field(min_length=1)
    paths: tuple[Annotated[str, AfterValidator(_checked_pattern)], ...] = Field(min_length=1)


_READ_ONLY: Final = (ServiceRule(methods=("GET", "HEAD"), paths=("/*",)),)


class ServiceDefinition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["http"] = "http"
    name: ServiceName
    url: Annotated[str, AfterValidator(_checked_url)]
    extra_hosts: tuple[Annotated[str, AfterValidator(_checked_host)], ...] = Field(
        default=(),
        description=f"Other hosts of the same API. A request picks one with the {SERVICE_HOST_HEADER} header",
    )
    allow: tuple[ServiceRule, ...] = Field(default=_READ_ONLY, min_length=1)
    source: Literal["default"] = Field(default="default", description="The secret manager that holds the key")
    auth: tuple[Placement, ...] = Field(min_length=1, max_length=8)
    how_to_use: str = Field(default="", max_length=4000)
    enabled: bool = True

    @model_validator(mode="after")
    def _one_key_per_place(self) -> "ServiceDefinition":
        places: Final = tuple(placement_target(placement) for placement in self.auth)
        if len(frozenset(places)) != len(places):
            raise ValueError("two keys can't go to the same place")
        return self


def placement_target(placement: HeaderPlacement | BasicPlacement | QueryPlacement) -> tuple[str, str]:
    """Where a key goes. Basic auth is the authorization header under another name."""
    match placement:
        case HeaderPlacement(name=name):
            return "header", name.lower()
        case BasicPlacement():
            return "header", "authorization"
        case QueryPlacement(name=name):
            return "query", name.lower()


ServiceStatus: TypeAlias = Literal["ready", "not_allowed"]


class ServiceAccess(BaseModel):
    """One service a session asked for, and whether it can be called right now."""

    model_config = ConfigDict(frozen=True)

    name: str
    base_url: str
    status: ServiceStatus


class ServiceListing(ServiceAccess):
    url: str
    extra_hosts: tuple[str, ...]
    allow: tuple[ServiceRule, ...]
    how_to_use: str


class ServicesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    services: tuple[ServiceListing, ...]


class DeleteServiceResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    deleted: Literal[True] = True
