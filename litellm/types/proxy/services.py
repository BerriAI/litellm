"""What agent sessions reach through LiteLLM, which adds the key or the login on the way: HTTP APIs and databases."""

import re
from typing import Annotated, Final, Literal, TypeAlias
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SecretStr,
    StringConstraints,
    Tag,
    TypeAdapter,
    model_validator,
)

from litellm.litellm_core_utils.untyped import is_mapping
from litellm.types.secret_managers.named import DEFAULT_MANAGER, SecretManagerName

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


_REF: Final = "The name of the secret that holds the key. Left out when each person connects their own"


class HeaderPlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    place: Literal["header"] = Field(alias="in")
    name: PlacedName
    prefix: str | None = Field(default=None, description="Written before the key with a space, like Bearer")
    ref: SecretRef | None = Field(default=None, description=_REF)


class BasicPlacement(BaseModel):
    """HTTP basic auth. Without a ``username`` the secret is ``user:password``, or a user name with no password."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    place: Literal["basic"] = Field(alias="in")
    username: Annotated[str, StringConstraints(pattern=r"^[^:\x00-\x1f\x7f]+$")] | None = None
    ref: SecretRef | None = Field(default=None, description=_REF)


class QueryPlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    place: Literal["query"] = Field(alias="in")
    name: PlacedName
    ref: SecretRef | None = Field(default=None, description=_REF)


Placement: TypeAlias = Annotated[HeaderPlacement | BasicPlacement | QueryPlacement, Field(discriminator="place")]


class ServiceRule(BaseModel):
    """Requests a session may send. ``*`` stands for one path segment, or for everything below when it comes last."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    methods: tuple[ServiceMethod, ...] = Field(min_length=1)
    paths: tuple[Annotated[str, AfterValidator(_checked_pattern)], ...] = Field(min_length=1)
    approval: Literal["required"] | None = Field(
        default=None,
        description="`required` when the person has to agree to each request first. It wins over any other rule "
        "that allows the same request",
    )


_READ_ONLY: Final = (ServiceRule(methods=("GET", "HEAD"), paths=("/*",)),)


class _Service(BaseModel):
    """What every type of service has."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ServiceName
    source: SecretManagerName = Field(
        default=DEFAULT_MANAGER,
        description="Where the key is. `default` for one everyone shares, in the proxy's own secret manager, or the "
        "name of a manager in `secret_managers`. `user` when each person connects theirs",
    )
    how_to_use: str = Field(default="", max_length=4000)
    enabled: bool = True


class HttpService(_Service):
    type: Literal["http"] = "http"
    url: Annotated[str, AfterValidator(_checked_url)]
    extra_hosts: tuple[Annotated[str, AfterValidator(_checked_host)], ...] = Field(
        default=(),
        description=f"Other hosts of the same API. A request picks one with the {SERVICE_HOST_HEADER} header",
    )
    allow: tuple[ServiceRule, ...] = Field(default=_READ_ONLY, min_length=1)
    auth: tuple[Placement, ...] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def _one_key_per_place(self) -> "HttpService":
        places: Final = tuple(placement_target(placement) for placement in self.auth)
        if len(frozenset(places)) != len(places):
            raise ValueError("two keys can't go to the same place")
        return self

    @model_validator(mode="after")
    def _one_key_from_one_owner(self) -> "HttpService":
        named: Final = tuple(placement.ref is not None for placement in self.auth)
        if self.source == "user" and (any(named) or len(named) != 1):
            raise ValueError("a service with source user has one place for the key, without a ref")
        if self.source != "user" and not all(named):
            raise ValueError("every place for a key needs a ref, unless source is user")
        return self


class DatabaseLogin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    username_ref: SecretRef
    password_ref: SecretRef


class PostgresService(_Service):
    """A Postgres database. What an agent may do in it is up to the rights of the account LiteLLM logs in with."""

    type: Literal["postgres"]
    host: Annotated[str, AfterValidator(_checked_host)] = Field(description="Host name, with a port unless it is 5432")
    database: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]+$", max_length=63)]
    tls: Literal["required", "off"] = Field(
        default="required", description="`off` only for a database on a trusted network"
    )
    ca_cert: str | None = Field(
        default=None,
        description="The authority that signed the database's certificate, as PEM text. Left out when this machine "
        "already trusts it",
    )
    auth: DatabaseLogin

    @model_validator(mode="after")
    def _shared_login(self) -> "PostgresService":
        if self.source == "user":
            raise ValueError("a database has one login that everyone shares, so its source can't be user")
        return self

    @property
    def address(self) -> tuple[str, int]:
        parts: Final = urlsplit(f"//{self.host}")
        return parts.hostname or "", parts.port or 5432


def _service_type(described: object) -> str:
    named: Final[object] = described.get("type", "http") if is_mapping(described) else getattr(described, "type", None)
    return named if isinstance(named, str) else ""


ServiceDefinition: TypeAlias = Annotated[
    Annotated[HttpService, Tag("http")] | Annotated[PostgresService, Tag("postgres")], Discriminator(_service_type)
]
SERVICE_DEFINITION: Final[TypeAdapter[ServiceDefinition]] = TypeAdapter(ServiceDefinition)


def secret_refs(service: ServiceDefinition) -> tuple[str, ...]:
    match service:
        case HttpService(auth=places):
            return tuple(place.ref for place in places if place.ref is not None)
        case PostgresService(auth=login):
            return login.username_ref, login.password_ref


def placement_target(placement: HeaderPlacement | BasicPlacement | QueryPlacement) -> tuple[str, str]:
    """Where a key goes. Basic auth is the authorization header under another name."""
    match placement:
        case HeaderPlacement(name=name):
            return "header", name.lower()
        case BasicPlacement():
            return "header", "authorization"
        case QueryPlacement(name=name):
            return "query", name.lower()


ServiceStatus: TypeAlias = Literal["ready", "not_connected", "not_allowed"]


class ServiceAccess(BaseModel):
    """One service a session asked for, and whether it can be called right now."""

    model_config = ConfigDict(frozen=True)

    name: str
    base_url: str
    status: ServiceStatus
    connect_url: str | None = Field(
        default=None, description="Where the person connects their own key, for a service that is `not_connected`"
    )


class ServiceListing(ServiceAccess):
    type: Literal["http", "postgres"] = Field(
        description="How to reach it. `http` takes requests under `base_url`. `postgres` takes a WebSocket at "
        "`base_url` with `/connect` added, which carries one client connection to the database",
    )
    url: str
    extra_hosts: tuple[str, ...]
    allow: tuple[ServiceRule, ...]
    how_to_use: str


class ServicesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    services: tuple[ServiceListing, ...]


class ManagedService(BaseModel):
    model_config = ConfigDict(frozen=True)

    definition: ServiceDefinition
    in_config_file: bool = Field(description="Set in the config file, so it can only be changed there")


class ServiceKeySource(BaseModel):
    """A place where the shared keys of services can be stored."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="What a service writes as its `source`")
    prefixes: tuple[str, ...] = Field(description="Every `ref` has to start with one of these")


class ManagedServicesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    services: tuple[ManagedService, ...]
    sources: tuple[ServiceKeySource, ...]


class ConnectServiceRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: SecretStr


class ServiceConnectionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    connected: bool


class DeleteServiceResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    deleted: Literal[True] = True
