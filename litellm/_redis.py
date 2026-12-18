# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import inspect
import json

# s/o [@Frank Colson](https://www.linkedin.com/in/frank-colson-422b9b183/) for this redis implementation
import os
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache, reduce
from types import MappingProxyType
from typing import Final
from urllib.parse import SplitResult, parse_qs, parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import redis
import redis.asyncio as async_redis
from pydantic import TypeAdapter
from redis.credentials import CredentialProvider

from litellm import get_secret, get_secret_str
from litellm._redis_credential_provider import (
    AzureADCredentialProvider,
    ElastiCacheIAMCredentialProvider,
    GCPIAMCredentialProvider,
    RefreshingPasswordCredentialProvider,
    generate_gcp_iam_access_token,
)
from litellm.constants import (
    DEFAULT_REDIS_PASSWORD_REFRESH_SECONDS,
    REDIS_CLUSTER_HEALTH_CHECK_INTERVAL,
    REDIS_CONNECTION_POOL_TIMEOUT,
    REDIS_SOCKET_TIMEOUT,
)
from litellm.litellm_core_utils.env_utils import get_env_float_in_range
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.secret_managers.main import (
    read_fresh_secret_from_manager,
    secret_is_listed_in_hosted_keys,
    secret_manager_would_be_consulted,
)

from ._logging import verbose_logger

_generate_gcp_iam_access_token = generate_gcp_iam_access_token

AZURE_REDIS_SCOPE: Final = "https://redis.azure.com/.default"
_UNWRAPPED_INIT: Final = TypeAdapter(object)

_PASSWORD_REFRESH_SETTING: Final = "password_refresh"
_SECRET_REFERENCE_PREFIX: Final = "os.environ/"
_DEFAULT_PASSWORD_SECRET: Final = "REDIS_PASSWORD"
_DEFAULT_URL_SECRET: Final = "REDIS_URL"

_AWS_IAM_KWARG_NAMES: Final = (
    "aws_iam_auth",
    "aws_iam_user_name",
    "aws_iam_cache_name",
    "aws_iam_region",
    "aws_iam_serverless",
)


def _unwrapped_init_args(cls: type) -> frozenset[str]:
    """Every parameter on a single class's own ``__init__``, decorator-unwrapped.

    Unlike ``_init_arg_names`` below, this does not walk the MRO: ``redis.Redis``
    and ``redis.RedisCluster`` (sync and async) each declare every real
    constructor parameter directly on their own ``__init__``, so MRO-walking is
    unnecessary — and it actively breaks the several tests here that mock the
    class with ``patch(..., autospec=True)``, since ``inspect.getmro`` needs a
    real ``__mro__`` that an autospec'd stand-in for a class does not provide.

    Still unwraps first: redis-py >= 7.4 decorates these ``__init__``s with
    ``@deprecated_args`` too, which the same class of bug as ``_init_arg_names``
    would otherwise silently empty this allowlist through (see its docstring).
    """
    spec: Final = inspect.getfullargspec(_UNWRAPPED_INIT.validate_python(inspect.unwrap(cls.__init__)))
    return frozenset(spec.args + spec.kwonlyargs)


def _get_redis_kwargs():
    # Only allow primitive arguments
    exclude_args: Final = {
        "self",
        "connection_pool",
        "retry",
    }

    include_args: Final = {
        "url",
        "redis_connect_func",
        "credential_provider",
        "gcp_service_account",
        "gcp_ssl_ca_certs",
        "azure_redis_ad_token",
        "azure_client_id",
        "azure_tenant_id",
        "azure_client_secret",
        *_AWS_IAM_KWARG_NAMES,
    }

    available_args: Final = {x for x in _unwrapped_init_args(redis.Redis) if x not in exclude_args} | include_args

    return available_args


def _init_arg_names(cls: type) -> frozenset[str]:
    """Every ``__init__`` parameter accepted anywhere in a class's MRO.

    Keyword-only parameters are included, and the MRO is walked because redis-py splits a
    connection's parameters between ``AbstractConnection`` and its concrete subclasses.

    Each ``__init__`` is unwrapped before introspection: redis-py >= 7.4 decorates
    ``AbstractConnection.__init__`` with ``@deprecated_args``, whose wrapper is declared
    ``(self, *args, **kwargs)`` — introspecting the wrapper directly loses every real
    parameter (``socket_timeout`` included), which silently emptied this allowlist and
    dropped the socket timeouts from url-configured connections. ``inspect.unwrap``
    follows the ``__wrapped__`` chain to the true signature and is a no-op on
    undecorated ``__init__``s.
    """
    return frozenset(
        name
        for klass in inspect.getmro(cls)
        if klass is not object
        for spec in (inspect.getfullargspec(_UNWRAPPED_INIT.validate_python(inspect.unwrap(klass.__init__))),)
        for name in spec.args + spec.kwonlyargs
    )


def _get_redis_url_kwargs(client: type | None = None) -> tuple[str, ...]:
    """Connection kwargs that redis-py forwards from ``from_url`` down to the connection.

    ``from_url`` is declared as ``(cls, url, **kwargs)``, so introspecting it yields no
    connection kwargs at all. What it really does is hand its kwargs to the connection
    class, so that class's signature is the allowlist.

    Taking the client's signature instead would be wrong in both directions: it omits
    nothing useful, but it admits client-only parameters such as
    ``single_connection_client`` and ``auto_close_connection_pool``, plus the ``ssl_*``
    family that only ``SSLConnection`` accepts. Those reach ``AbstractConnection`` and
    raise ``TypeError`` the first time a connection is created. TLS on a url config is
    selected by the ``rediss://`` scheme, which picks ``SSLConnection`` on its own.
    """
    if client is None:
        client = redis.Redis
    connection_cls: Final = async_redis.Connection if client is async_redis.Redis else redis.Connection

    exclude_args: Final = frozenset(
        {
            "self",
            "connection_pool",
            "retry",
        }
    )

    # Only allow primitive arguments
    include_args: Final = ("url", "max_connections")

    return tuple(x for x in _init_arg_names(connection_cls) if x not in exclude_args) + include_args


def _get_redis_cluster_kwargs(client: type | None = None):
    """Config kwargs the target cluster client's constructor actually accepts.

    Defaults to the sync ``redis.RedisCluster``, but the async cluster client
    (``redis.asyncio.cluster.RedisCluster``) declares connection settings such as
    ``decode_responses`` on its own constructor, where the sync class takes them
    through ``**kwargs`` and so never names them in its signature. Introspecting
    only the sync class regardless of which client is actually built silently
    drops those for every async cluster caller.
    """
    if client is None:
        client = redis.RedisCluster

    # Only allow primitive arguments
    exclude_args: Final = {"self", "connection_pool", "retry", "host", "port", "startup_nodes"}

    available_args = {x for x in _unwrapped_init_args(client) if x not in exclude_args}
    available_args |= {
        "password",
        "username",
        "ssl",
        "ssl_cert_reqs",
        "ssl_check_hostname",
        "ssl_ca_certs",
        "redis_connect_func",  # Needed for sync clusters and IAM detection
        "credential_provider",
        "gcp_service_account",
        "gcp_ssl_ca_certs",
        "azure_redis_ad_token",
        "azure_client_id",
        "azure_tenant_id",
        "azure_client_secret",
        "max_connections",
        "socket_timeout",
        "socket_connect_timeout",
        "health_check_interval",
        "socket_keepalive",
    }

    return available_args


def _get_redis_env_kwarg_mapping():
    PREFIX: Final = "REDIS_"

    exclude_from_environment: Final = frozenset({"credential_provider"})
    return {f"{PREFIX}{x.upper()}": x for x in _get_redis_kwargs() if x not in exclude_from_environment}


def _str_to_bool(value: str) -> bool:
    return value.lower() in ("true", "1", "yes")


def _coerce_redis_kwargs_types(
    redis_kwargs: Mapping[str, object],
    client: type | tuple[type, ...] = redis.Redis,
) -> dict[str, object]:  # mutable-ok: a caller mutates the returned kwargs before constructing its client
    """Coerces string values to the numeric/boolean type ``client``'s constructor
    declares for that parameter. ``client`` may be a tuple of client classes; a
    parameter's type is taken from the first signature that declares it, which
    lets cluster callers coerce cluster-only kwargs such as
    ``cluster_error_retry_attempts`` alongside the shared connection kwargs.

    Environment variables are always strings, and Helm ``--set`` stringifies values
    too, so a config value like ``health_check_interval`` or ``socket_timeout``
    can arrive as ``"30"``/``"5.5"`` rather than a real number. redis-py's own
    connection-health-check arithmetic (``loop.time() + self.health_check_interval``)
    then raises ``TypeError`` on every Redis operation instead of connecting.

    ``max_connections``, ``socket_timeout``, and ``socket_connect_timeout`` use an
    explicit target type rather than the parameter's own signature default: redis-py
    8.x changed the timeout defaults from ``None`` to int ``5``, so inferring the
    type from the default would make a fractional ``"5.5"`` fail ``int()`` and get
    silently dropped on 8.x while working on older versions. ``socket_keepalive``
    is explicit too: its signature default is ``None``, which carries no type to
    infer from, and leaving it a string makes ``"false"`` truthy.
    """
    signatures: Final = tuple(inspect.signature(c) for c in (client if isinstance(client, tuple) else (client,)))
    explicit_param_types: Final = MappingProxyType(
        {
            "max_connections": int,
            "socket_timeout": float,
            "socket_connect_timeout": float,
            "socket_keepalive": bool,
        }
    )
    result: Final = dict(redis_kwargs)
    for key, value in redis_kwargs.items():
        if not isinstance(value, str):
            continue
        param = next((sig.parameters[key] for sig in signatures if key in sig.parameters), None)
        if param is None:
            continue
        explicit_type = explicit_param_types.get(key)
        if explicit_type is bool:
            result[key] = _str_to_bool(value)
            continue
        if explicit_type is not None:
            try:
                result[key] = explicit_type(value)
            except (ValueError, TypeError):
                del result[key]
            continue
        default: object = param.default  # pyright: ignore[reportAny]  # inspect.Parameter.default is stubbed as Any
        if default is inspect.Parameter.empty:
            continue
        # bool must be checked before int, since bool subclasses int
        if isinstance(default, bool):
            result[key] = _str_to_bool(value)
        elif isinstance(default, int):
            try:
                result[key] = int(value)
            except (ValueError, TypeError):
                del result[key]
        elif isinstance(default, float):
            try:
                result[key] = float(value)
            except (ValueError, TypeError):
                del result[key]
    return result


def _redis_kwargs_from_environment() -> dict[str, object]:
    mapping: Final = _get_redis_env_kwarg_mapping()

    return_dict: Final[dict[str, object]] = {}
    for k, v in mapping.items():
        value = get_secret(k, default_value=None)
        if value is not None:
            return_dict[v] = value
    return return_dict


def _coerces_to_true(value: object | None) -> bool:
    return _str_to_bool(value) if isinstance(value, str) else bool(value)


def _uses_tls(redis_kwargs: Mapping[str, object]) -> bool:
    if redis_kwargs.get("startup_nodes") is not None:
        return _coerces_to_true(redis_kwargs.get("ssl"))
    url: Final = redis_kwargs.get("url")
    if isinstance(url, str):
        return urlsplit(url).scheme.lower() == "rediss"
    return _coerces_to_true(redis_kwargs.get("ssl"))


def _build_elasticache_iam_provider(redis_kwargs: Mapping[str, object]) -> ElastiCacheIAMCredentialProvider:
    user_name: Final = redis_kwargs.get("aws_iam_user_name")
    cache_name: Final = redis_kwargs.get("aws_iam_cache_name")
    region: Final = redis_kwargs.get("aws_iam_region")
    required_settings: Final = (
        ("aws_iam_user_name", user_name),
        ("aws_iam_cache_name", cache_name),
        ("aws_iam_region", region),
    )
    missing_settings: Final = tuple(name for name, value in required_settings if not value)
    if missing_settings:
        raise ValueError("AWS ElastiCache IAM Redis authentication requires: " + ", ".join(missing_settings))

    return ElastiCacheIAMCredentialProvider(
        user_name=str(user_name),
        cache_name=str(cache_name),
        region=str(region),
        is_serverless=_coerces_to_true(redis_kwargs.get("aws_iam_serverless")),
    )


def create_gcp_iam_redis_connect_func(
    service_account: str,
    ssl_ca_certs: str | None = None,
) -> Callable[..., None]:
    """
    Creates a custom Redis connection function for GCP IAM authentication.

    Args:
        service_account: GCP service account in format 'projects/-/serviceAccounts/name@project.iam.gserviceaccount.com'
        ssl_ca_certs: Path to SSL CA certificate file for secure connections

    Returns:
        A connection function that can be used with Redis clients
    """

    def iam_connect(self):
        """Initialize the connection and authenticate using GCP IAM"""
        from redis.exceptions import (
            AuthenticationError,
            AuthenticationWrongNumberOfArgsError,
        )
        from redis.utils import str_if_bytes

        self._parser.on_connect(self)

        auth_args: Final = (generate_gcp_iam_access_token(service_account),)
        self.send_command("AUTH", *auth_args, check_health=False)

        try:
            auth_response = self.read_response()
        except AuthenticationWrongNumberOfArgsError:
            # Fallback to password auth if IAM fails
            if hasattr(self, "password") and self.password:
                self.send_command("AUTH", self.password, check_health=False)
                auth_response = self.read_response()
            else:
                raise

        if str_if_bytes(auth_response) != "OK":
            raise AuthenticationError("GCP IAM authentication failed")

    return iam_connect


def _build_azure_credential(
    azure_client_id: str | None = None,
    azure_tenant_id: str | None = None,
    azure_client_secret: str | None = None,
):
    """
    Build a long-lived Azure credential object.

    Azure SDK credentials cache tokens internally and handle expiry/refresh
    transparently, so this should be called once and the result reused.
    """
    try:
        from azure.identity import (
            ClientSecretCredential,
            DefaultAzureCredential,
            ManagedIdentityCredential,
        )
    except ImportError:
        raise ImportError(
            "azure-identity is required for Azure AD Redis authentication. Install it with: pip install azure-identity"
        )

    _client_id: Final = azure_client_id or os.environ.get("AZURE_CLIENT_ID")
    _tenant_id: Final = azure_tenant_id or os.environ.get("AZURE_TENANT_ID")
    _client_secret: Final = azure_client_secret or os.environ.get("AZURE_CLIENT_SECRET")

    if _client_id and _tenant_id and _client_secret:
        return ClientSecretCredential(
            client_id=_client_id,
            tenant_id=_tenant_id,
            client_secret=_client_secret,
        )
    elif _client_id:
        return ManagedIdentityCredential(client_id=_client_id)
    else:
        return DefaultAzureCredential()


def _generate_azure_ad_redis_token(
    azure_client_id: str | None = None,
    azure_tenant_id: str | None = None,
    azure_client_secret: str | None = None,
) -> str:
    """
    One-shot helper that builds a credential and fetches a single Azure AD
    access token for Redis. Each call rebuilds the credential and performs a
    network round-trip, so it should not be used in steady-state Redis flows
    — the sync (``create_azure_ad_redis_connect_func``) and async paths
    (``AzureADCredentialProvider``) keep the credential alive across
    connections so the Azure SDK's internal cache + silent refresh apply.
    """
    credential: Final = _build_azure_credential(
        azure_client_id=azure_client_id,
        azure_tenant_id=azure_tenant_id,
        azure_client_secret=azure_client_secret,
    )
    token: Final = credential.get_token(AZURE_REDIS_SCOPE)
    return token.token


def create_azure_ad_redis_connect_func(
    azure_client_id: str | None = None,
    azure_tenant_id: str | None = None,
    azure_client_secret: str | None = None,
) -> Callable[..., None]:
    """
    Creates a custom Redis connection function for Azure AD authentication.

    Used for sync Redis clients. The credential is created once (captured by the
    closure) and reused across connections — the Azure SDK handles token caching
    and silent renewal internally. Only ``get_token`` is called per connection.
    """
    credential: Final = _build_azure_credential(
        azure_client_id=azure_client_id,
        azure_tenant_id=azure_tenant_id,
        azure_client_secret=azure_client_secret,
    )

    def ad_connect(self):
        """Initialize the connection and authenticate using Azure AD"""
        from redis.exceptions import (
            AuthenticationError,
            AuthenticationWrongNumberOfArgsError,
        )
        from redis.utils import str_if_bytes

        self._parser.on_connect(self)

        access_token: Final = credential.get_token(AZURE_REDIS_SCOPE).token

        # Only include username when explicitly set — sending AUTH "" <token>
        # is invalid for most ACL-configured Azure Redis instances.
        username: Final = os.environ.get("REDIS_USERNAME", "")
        if username:
            auth_args = (username, access_token)
        else:
            auth_args = (access_token,)

        self.send_command("AUTH", *auth_args, check_health=False)

        try:
            auth_response = self.read_response()
        except AuthenticationWrongNumberOfArgsError:
            # Fallback: try with just the token (Redis < 6 / no ACL)
            self.send_command("AUTH", access_token, check_health=False)
            auth_response = self.read_response()

        if str_if_bytes(auth_response) != "OK":
            raise AuthenticationError("Azure AD authentication failed for Redis")

    # Attach the live credential object so async paths can wrap it in
    # AzureADCredentialProvider for refresh-aware token retrieval. The raw
    # client_id/tenant_id/secret are intentionally NOT exposed here — the
    # credential closure already holds them.
    ad_connect._azure_credential = credential
    return ad_connect


def get_redis_url_from_environment():
    if "REDIS_URL" in os.environ:
        return os.environ["REDIS_URL"]

    if "REDIS_HOST" not in os.environ or "REDIS_PORT" not in os.environ:
        raise ValueError("Either 'REDIS_URL' or both 'REDIS_HOST' and 'REDIS_PORT' must be specified for Redis.")

    if "REDIS_SSL" in os.environ and os.environ["REDIS_SSL"].lower() == "true":
        redis_protocol = "rediss"
    else:
        redis_protocol = "redis"

    # Build authentication part of URL
    auth_part = ""
    if "REDIS_USERNAME" in os.environ and "REDIS_PASSWORD" in os.environ:
        auth_part = f"{os.environ['REDIS_USERNAME']}:{os.environ['REDIS_PASSWORD']}@"
    elif "REDIS_PASSWORD" in os.environ:
        auth_part = f"{os.environ['REDIS_PASSWORD']}@"

    return f"{redis_protocol}://{auth_part}{os.environ['REDIS_HOST']}:{os.environ['REDIS_PORT']}"


def _joined_url(parts: SplitResult) -> str:
    """`urlunsplit`, keeping the `//` of a `unix://` url, which urllib writes only for schemes it knows carry a host."""
    joined: Final = urlunsplit(parts)
    marker: Final = f"{parts.scheme}://"
    if not parts.scheme or joined.startswith(marker):
        return joined
    return marker + joined.removeprefix(f"{parts.scheme}:")


def _url_without_userinfo(url: str) -> str:
    parts: Final = urlsplit(url)
    return _joined_url(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))


def _setting_text(redis_kwargs: Mapping[str, object], setting: str) -> str | None:
    value: Final = redis_kwargs.get(setting)
    return value if isinstance(value, str) and value else None


def _or_secrets(value: object, read: Callable[[str], object], *names: str) -> object:
    return reduce(lambda found, name: found or read(name), names, value)


def password_refresh_enabled(setting: object) -> bool:
    """Whether a Redis config's `password_refresh` value, or else the `REDIS_PASSWORD_REFRESH` environment
    variable, turns the refresh on."""
    if isinstance(setting, str) and setting.startswith(_SECRET_REFERENCE_PREFIX):
        return _coerces_to_true(get_secret(setting))
    if setting is not None:
        return _coerces_to_true(setting)
    return _coerces_to_true(os.environ.get("REDIS_PASSWORD_REFRESH"))


def _reference_name(value: object) -> str | None:
    if isinstance(value, str) and value.startswith(_SECRET_REFERENCE_PREFIX):
        return value.removeprefix(_SECRET_REFERENCE_PREFIX)
    return None


def refreshed_reference_keys(
    params: Mapping[str, object], password_key: str = "password", url_key: str = "url"
) -> frozenset[str]:
    """The settings whose `os.environ/` references password refresh may re-read: the password and the url. Which one
    a client re-reads depends on its target, settled when the client is built."""
    return frozenset(key for key in (password_key, url_key) if _reference_name(params.get(key)) is not None)


def resolve_secret_references(params: Mapping[str, object], kept_references: frozenset[str]) -> Mapping[str, object]:
    """Resolve the `os.environ/` references in a Redis config, except `kept_references`, the settings password
    refresh re-reads by name."""
    return {
        key: get_secret(value)
        if isinstance(value, str) and value.startswith(_SECRET_REFERENCE_PREFIX) and key not in kept_references
        else value
        for key, value in params.items()
    }


_FIRST_RESOLUTIONS: Final[dict[str, object]] = {}  # mutable-ok: what each kept reference first resolved to


def remember_kept_reference(reference: object, value: object) -> None:
    """Record what a reference password refresh keeps resolved to when the config loaded, so the clients built from
    it connect to that endpoint without reading the secret again."""
    name: Final = _reference_name(reference)
    if name is not None and value is not None:
        _ = _FIRST_RESOLUTIONS.setdefault(name, value)


def _first_resolution(name: str) -> object:
    """What the reference to `name` first resolved to, read until a read finds a value."""
    if name in _FIRST_RESOLUTIONS:
        return _FIRST_RESOLUTIONS[name]
    value: Final = get_secret(name)
    if value is not None:
        _FIRST_RESOLUTIONS[name] = value
    return value


def _default_password_is_named() -> bool:
    """Whether REDIS_PASSWORD is listed in `hosted_keys` or set in the environment, even when reading it found no
    value."""
    return secret_is_listed_in_hosted_keys(_DEFAULT_PASSWORD_SECRET) or bool(os.environ.get(_DEFAULT_PASSWORD_SECRET))


def _read_refreshed_password(secret_name: str) -> str | None:
    if not secret_manager_would_be_consulted(secret_name):
        return os.environ.get(secret_name)
    return read_fresh_secret_from_manager(secret_name)


def _read_refreshed_url_password(secret_name: str) -> str | None:
    url: Final = _read_refreshed_password(secret_name)
    return None if url is None else _url_credentials({"url": url})[1]


@lru_cache(maxsize=None)
def _refreshing_password_provider(
    secret_name: str, username: str | None, holds_a_url: bool = False
) -> RefreshingPasswordCredentialProvider:
    if not secret_manager_would_be_consulted(secret_name):
        _warn_once(
            f"Redis password_refresh reads {secret_name} from the process environment, which does not change while "
            f"the proxy runs. Set key_management_system, and list {secret_name} in hosted_keys when hosted_keys is "
            "set, so the refresh reads the secret manager."
        )
    return RefreshingPasswordCredentialProvider(
        secret_name=secret_name,
        read=_read_refreshed_url_password if holds_a_url else _read_refreshed_password,
        refresh_seconds=get_env_float_in_range(
            "REDIS_PASSWORD_REFRESH_SECONDS", DEFAULT_REDIS_PASSWORD_REFRESH_SECONDS, 0.0, 86400.0
        ),
        username=username,
    )


@lru_cache(maxsize=None)
def _warn_once(message: str) -> None:
    verbose_logger.warning(message)


def _refreshed_secret_name(configured: object, default: str, what: str) -> str | None:
    if configured is None:
        return default
    reference: Final = _reference_name(configured)
    if reference is None:
        _warn_once(
            f"Redis password_refresh is on, but a Redis client was given its {what} as a fixed value instead of an "
            "os.environ/ reference, so that password cannot be re-read and stays fixed."
        )
    return reference


_URL_QUERY_CREDENTIALS: Final = frozenset({"username", "password"})


def _url_credentials(merged: Mapping[str, object]) -> tuple[str | None, str | None]:
    """The username and password a Redis url carries, in its userinfo or in its query."""
    url: Final = _setting_text(merged, "url")
    if url is None:
        return None, None
    parts: Final = urlsplit(url)
    query: Final = parse_qs(parts.query)
    return (
        (unquote(parts.username) if parts.username else None) or _first_query_value(query, "username"),
        (unquote(parts.password) if parts.password else None) or _first_query_value(query, "password"),
    )


def _first_query_value(query: Mapping[str, Sequence[str]], name: str) -> str | None:
    """The first value of a query setting the url repeats, decoded once more the way redis-py decodes it before it
    connects."""
    values: Final = query.get(name)
    return unquote(values[0]) if values else None


def _url_without_query_credentials(url: str) -> str:
    parts: Final = urlsplit(url)
    pairs: Final = parse_qsl(parts.query, keep_blank_values=True)
    kept: Final = tuple(pair for pair in pairs if pair[0] not in _URL_QUERY_CREDENTIALS)
    if len(kept) == len(pairs):
        return url
    return _joined_url(parts._replace(query=urlencode(kept)))


def _with_provider(
    merged: Mapping[str, object], provider: RefreshingPasswordCredentialProvider
) -> Mapping[str, object]:
    if merged.get("sentinel_nodes") and merged.get("sentinel_password") is not None:
        _warn_once(
            "Redis password_refresh re-reads the Redis password, but the Sentinel monitors' own password "
            "(sentinel_password) is read once at startup and stays fixed."
        )
    url: Final = _setting_text(merged, "url")
    return {
        **{k: v for k, v in merged.items() if k != "password"},
        **({} if url is None else {"url": _url_without_userinfo(_url_without_query_credentials(url))}),
        "credential_provider": provider,
    }


def _password_can_appear_later(configured_password: object) -> bool:
    """Whether a password that read nothing at startup can still be created later: one the config names by reference,
    or the default REDIS_PASSWORD when hosted_keys or the environment names it."""
    if _reference_name(configured_password) is not None:
        return True
    return configured_password is None and _default_password_is_named()


def _cluster_clients_would_drop_the_url_s_tls(merged: Mapping[str, object]) -> bool:
    url: Final = _setting_text(merged, "url")
    if url is None or not merged.get("startup_nodes"):
        return False
    return urlsplit(url).scheme.lower() == "rediss" and not _coerces_to_true(merged.get("ssl"))


def _with_refreshing_password(
    merged: Mapping[str, object], configured_password: object, configured_url: object
) -> Mapping[str, object] | None:
    """`merged` with its password taken over by a refreshing password reader, or None when password refresh cannot
    re-read this client's password."""
    password: Final = _setting_text(merged, "password")
    url_username, url_password = _url_credentials(merged)
    username: Final = _setting_text(merged, "username") or url_username
    has_url: Final = _setting_text(merged, "url") is not None
    if url_password and _cluster_clients_would_drop_the_url_s_tls(merged):
        _warn_once(
            "Redis password_refresh is on, but this Redis Cluster config holds a password in its url, a rediss:// url "
            "that only the sync cluster client reads. Without `ssl: true` the other cluster clients would send that "
            "password without TLS, so no password of this cluster is re-read. To have it re-read over TLS, leave the "
            "url out and give the password in the `password` setting with `ssl: true`."
        )
        return None
    if has_url and url_password:
        url_secret: Final = _refreshed_secret_name(configured_url, _DEFAULT_URL_SECRET, "Redis url with a password")
        if url_secret is None:
            return None
        url_provider: Final = _refreshing_password_provider(
            url_secret, url_username or _setting_text(merged, "username"), holds_a_url=True
        )
        url_provider.seed(url_password)
        return _with_provider(merged, url_provider)
    if has_url and not merged.get("startup_nodes"):
        return None
    if password is None and not _password_can_appear_later(configured_password):
        return None
    secret_name: Final = _refreshed_secret_name(configured_password, _DEFAULT_PASSWORD_SECRET, "password")
    if secret_name is None:
        return None
    provider: Final = _refreshing_password_provider(secret_name, username)
    if password is not None:
        provider.seed(password)
    return _with_provider(merged, provider)


def merge_redis_kwargs(
    env_overrides: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: _get_redis_client_logic swaps settings for client objects in place
    if not password_refresh_enabled(env_overrides.get(_PASSWORD_REFRESH_SETTING)):
        return _merged_redis_settings(env_overrides, frozenset())[0]
    remembered, refreshable = _merged_redis_settings(env_overrides, refreshed_reference_keys(env_overrides))
    refreshed: Final = (
        _with_refreshing_password(remembered, env_overrides.get("password"), env_overrides.get("url"))
        if refreshable
        else None
    )
    return remembered if refreshed is None else dict(refreshed)


def _merged_redis_settings(
    env_overrides: Mapping[str, object], first_resolved: frozenset[str]
) -> tuple[dict[str, object], bool]:  # mutable-ok: merge_redis_kwargs hands the settings to its caller
    """The caller's settings over the REDIS_* environment, and whether password refresh may take over their password.
    The `os.environ/` references of `first_resolved` resolve to what they first resolved to, without another read."""
    overrides: Final = {
        k: (_first_resolution if k in first_resolved else get_secret)(v.replace("os.environ/", ""))
        if isinstance(v, str) and v.startswith("os.environ/")
        else v
        for k, v in env_overrides.items()
        if k != _PASSWORD_REFRESH_SETTING
    }
    # An explicitly configured connection target outranks REDIS_URL from the
    # environment. Without this, the url branch strips the caller's
    # host/port/password and silently connects to whatever REDIS_URL names.
    caller_named_a_target: Final = any(
        overrides.get(key) is not None for key in ("host", "startup_nodes", "sentinel_nodes")
    )
    drops_environment_url: Final = caller_named_a_target and overrides.get("url") is None
    layered: Final = {
        **{k: v for k, v in _redis_kwargs_from_environment().items() if not (k == "url" and drops_environment_url)},
        **overrides,
    }

    def fallback(setting: str, read: Callable[[str], object], *names: str) -> tuple[str, object]:
        return setting, _or_secrets(layered.get(setting), read, *names)

    targets: Final = (
        fallback("startup_nodes", get_secret, "REDIS_CLUSTER_NODES"),
        fallback("sentinel_nodes", get_secret, "REDIS_SENTINEL_NODES"),
        fallback("sentinel_password", get_secret_str, "REDIS_SENTINEL_PASSWORD"),
        fallback("service_name", get_secret, "REDIS_SERVICE_NAME"),
    )
    if layered.get("credential_provider") is not None:
        return {
            **{k: v for k, v in layered.items() if k != "username"},
            **{k: v for k, v in targets if v is not None},
        }, False

    identities: Final = dict(
        (
            fallback("gcp_service_account", get_secret_str, "REDIS_GCP_SERVICE_ACCOUNT"),
            fallback("gcp_ssl_ca_certs", get_secret_str, "REDIS_GCP_SSL_CA_CERTS"),
            fallback("azure_redis_ad_token", get_secret, "REDIS_AZURE_AD_TOKEN"),
        )
    )
    gcp_enabled: Final = identities["gcp_service_account"] is not None
    azure_enabled: Final = str(identities["azure_redis_ad_token"]).lower() == "true"
    azure: Final = (
        (
            fallback("azure_client_id", get_secret_str, "AZURE_CLIENT_ID"),
            fallback("azure_tenant_id", get_secret_str, "AZURE_TENANT_ID"),
            fallback("azure_client_secret", get_secret_str, "AZURE_CLIENT_SECRET"),
        )
        if azure_enabled and not gcp_enabled
        else ()
    )
    aws: Final = (
        (fallback("aws_iam_region", get_secret_str, "AWS_REGION", "AWS_DEFAULT_REGION"),)
        if _coerces_to_true(layered.get("aws_iam_auth")) and not gcp_enabled and not azure_enabled
        else ()
    )
    filled: Final = (*targets, *identities.items(), *azure, *aws)
    merged: Final = {**layered, **{k: v for k, v in filled if v is not None}}
    iam_enabled: Final = gcp_enabled or azure_enabled or _coerces_to_true(layered.get("aws_iam_auth"))
    return merged, not iam_enabled


def _get_redis_client_logic(**env_overrides: object) -> dict[str, object]:
    """
    Common functionality across sync + async redis client implementations
    """
    redis_kwargs: Final = merge_redis_kwargs(env_overrides)

    _startup_nodes: Final = redis_kwargs.get("startup_nodes") or None

    # If startup_nodes resolved to None (not set by kwarg or env), remove the key
    # entirely so callers can rely on key presence as a reliable cluster-mode signal.
    if _startup_nodes is not None and isinstance(_startup_nodes, str):
        redis_kwargs["startup_nodes"] = json.loads(_startup_nodes)
    elif _startup_nodes is None:
        redis_kwargs.pop("startup_nodes", None)

    _sentinel_nodes: Final = redis_kwargs.get("sentinel_nodes")
    if isinstance(_sentinel_nodes, str):
        redis_kwargs["sentinel_nodes"] = json.loads(_sentinel_nodes)

    if redis_kwargs.get("credential_provider") is None:
        # Handle GCP IAM authentication
        _gcp_service_account: Final = _setting_text(redis_kwargs, "gcp_service_account")
        _gcp_ssl_ca_certs: Final = _setting_text(redis_kwargs, "gcp_ssl_ca_certs")

        if _gcp_service_account is not None:
            verbose_logger.debug("Setting up GCP IAM authentication for Redis with service account.")
            redis_kwargs["redis_connect_func"] = create_gcp_iam_redis_connect_func(
                service_account=_gcp_service_account, ssl_ca_certs=_gcp_ssl_ca_certs
            )
            # Store GCP service account in redis_connect_func for async cluster access
            redis_kwargs["redis_connect_func"]._gcp_service_account = _gcp_service_account

            # Only enable SSL if explicitly requested AND SSL CA certs are provided
            if _gcp_ssl_ca_certs and redis_kwargs.get("ssl", False):
                redis_kwargs["ssl_ca_certs"] = _gcp_ssl_ca_certs

        # Handle Azure AD authentication (after GCP IAM block)
        _azure_redis_ad_token: Final = redis_kwargs.get("azure_redis_ad_token") or None

        _azure_ad_enabled: Final = _azure_redis_ad_token is not None and str(_azure_redis_ad_token).lower() == "true"
        _aws_iam_enabled: Final = _coerces_to_true(redis_kwargs.get("aws_iam_auth"))

        if _azure_ad_enabled and _gcp_service_account is not None:
            verbose_logger.warning(
                "Both GCP IAM (gcp_service_account) and Azure AD (azure_redis_ad_token) are configured for Redis. "
                "Using GCP IAM. Remove one to avoid misconfiguration."
            )

        if _azure_ad_enabled and _gcp_service_account is None:
            _azure_client_id: Final = _setting_text(redis_kwargs, "azure_client_id")
            _azure_tenant_id: Final = _setting_text(redis_kwargs, "azure_tenant_id")
            _azure_client_secret: Final = _setting_text(redis_kwargs, "azure_client_secret")

            verbose_logger.debug("Setting up Azure AD authentication for Redis.")
            redis_kwargs["redis_connect_func"] = create_azure_ad_redis_connect_func(
                azure_client_id=_azure_client_id,
                azure_tenant_id=_azure_tenant_id,
                azure_client_secret=_azure_client_secret,
            )
            # Marker for async paths to detect Azure AD auth. The live credential
            # object is attached separately as `_azure_credential` by
            # `create_azure_ad_redis_connect_func`; the raw client_id/tenant_id/secret
            # are intentionally NOT exposed on the function to avoid leaking
            # credentials via inspection or logging.
            redis_kwargs["redis_connect_func"]._azure_redis_ad_token = True

        if _aws_iam_enabled and _gcp_service_account is not None:
            verbose_logger.warning(
                "Both GCP IAM (gcp_service_account) and AWS ElastiCache IAM (aws_iam_auth) are configured "
                "for Redis. Using GCP IAM. Remove one to avoid misconfiguration."
            )
        elif _aws_iam_enabled and _azure_ad_enabled:
            verbose_logger.warning(
                "Both Azure AD (azure_redis_ad_token) and AWS ElastiCache IAM (aws_iam_auth) are configured "
                "for Redis. Using Azure AD. Remove one to avoid misconfiguration."
            )
        elif _aws_iam_enabled:
            if not _uses_tls(redis_kwargs):
                raise ValueError("AWS ElastiCache IAM Redis authentication requires TLS")
            verbose_logger.debug("Setting up AWS ElastiCache IAM authentication for Redis.")
            redis_kwargs["credential_provider"] = _build_elasticache_iam_provider(redis_kwargs)

    redis_kwargs.pop("gcp_service_account", None)
    redis_kwargs.pop("gcp_ssl_ca_certs", None)

    # Always remove Azure-specific kwargs that shouldn't be passed to Redis client
    redis_kwargs.pop("azure_redis_ad_token", None)
    redis_kwargs.pop("azure_client_id", None)
    redis_kwargs.pop("azure_tenant_id", None)
    redis_kwargs.pop("azure_client_secret", None)
    for aws_iam_key in _AWS_IAM_KWARG_NAMES:
        redis_kwargs.pop(aws_iam_key, None)

    if redis_kwargs.get("credential_provider") is not None:
        redis_kwargs.pop("redis_connect_func", None)
        redis_kwargs.pop("username", None)
        redis_kwargs.pop("password", None)
        _url: Final = redis_kwargs.get("url")
        if isinstance(_url, str):
            redis_kwargs["url"] = _url_without_userinfo(_url)

    if "url" in redis_kwargs and redis_kwargs["url"] is not None:
        # Only strip host/port/db/password when not routing to a cluster.
        # When startup_nodes is also present the cluster path takes priority and
        # needs the password for authentication.
        if not redis_kwargs.get("startup_nodes"):
            redis_kwargs.pop("host", None)
            redis_kwargs.pop("port", None)
            redis_kwargs.pop("db", None)
            redis_kwargs.pop("password", None)
    elif (
        "startup_nodes" in redis_kwargs
        and redis_kwargs["startup_nodes"] is not None
        or "sentinel_nodes" in redis_kwargs
        and redis_kwargs["sentinel_nodes"] is not None
    ):
        pass
    elif "host" not in redis_kwargs or redis_kwargs["host"] is None:
        raise ValueError("Either 'host' or 'url' must be specified for redis.")

    # litellm.print_verbose(f"redis_kwargs: {redis_kwargs}")
    coercion_client: Final = (
        (redis.Redis, redis.RedisCluster, async_redis.RedisCluster)
        if redis_kwargs.get("startup_nodes")
        else redis.Redis
    )
    coerced_kwargs: Final = _coerce_redis_kwargs_types(redis_kwargs, client=coercion_client)
    if coerced_kwargs.get("socket_timeout") is None:
        coerced_kwargs["socket_timeout"] = REDIS_SOCKET_TIMEOUT
    return coerced_kwargs


def init_redis_cluster(redis_kwargs) -> redis.RedisCluster:
    _redis_cluster_nodes_in_env: Final[str | None] = get_secret("REDIS_CLUSTER_NODES")
    if _redis_cluster_nodes_in_env is not None:
        try:
            redis_kwargs["startup_nodes"] = json.loads(_redis_cluster_nodes_in_env)
        except json.JSONDecodeError:
            raise ValueError(
                "REDIS_CLUSTER_NODES environment variable is not valid JSON. Please ensure it's properly formatted."
            )

    verbose_logger.debug("init_redis_cluster: startup nodes are being initialized.")
    from redis.cluster import ClusterNode

    auth_kwargs: Final = _credential_provider_auth_kwargs(redis_kwargs)
    args: Final = _get_redis_cluster_kwargs()
    cluster_kwargs: Final = {}
    for arg in auth_kwargs:
        if arg in args:
            cluster_kwargs[arg] = auth_kwargs[arg]

    new_startup_nodes: Final[list[ClusterNode]] = []

    for item in redis_kwargs["startup_nodes"]:
        new_startup_nodes.append(ClusterNode(**item))

    cluster_kwargs.pop("startup_nodes", None)
    return redis.RedisCluster(startup_nodes=new_startup_nodes, **cluster_kwargs)


def _get_redis_sentinel_connection_kwargs(redis_kwargs: Mapping[str, object]) -> dict:
    connection_kwargs: Final[dict[str, object]] = {}
    args: Final = _get_redis_kwargs()
    for arg in redis_kwargs:
        if arg in args:
            connection_kwargs[arg] = redis_kwargs[arg]

    return connection_kwargs


def _init_redis_sentinel(redis_kwargs) -> redis.Redis:
    sentinel_nodes: Final = redis_kwargs.get("sentinel_nodes")
    sentinel_password: Final = redis_kwargs.get("sentinel_password")
    service_name: Final = redis_kwargs.get("service_name")
    connection_kwargs: Final = _get_redis_sentinel_connection_kwargs(redis_kwargs)
    sentinel_kwargs: Final = _sentinel_auth_kwargs(connection_kwargs, sentinel_password)

    if not sentinel_nodes or not service_name:
        raise ValueError("Both 'sentinel_nodes' and 'service_name' are required for Redis Sentinel.")

    verbose_logger.debug("init_redis_sentinel: sentinel nodes are being initialized.")

    # Set up the Sentinel client
    sentinel: Final = redis.Sentinel(
        sentinel_nodes,
        sentinel_kwargs=sentinel_kwargs,
    )

    # Return the master instance for the given service

    return sentinel.master_for(service_name, **connection_kwargs)


def _sentinel_auth_kwargs(connection_kwargs: Mapping[str, object], sentinel_password: str | None) -> dict[str, object]:
    """The Sentinel monitors are separate servers that authenticate with their own password, so the
    data node's credential provider never belongs on them: leaving it there makes redis-py send the
    data node's token to a monitor, which fails whether the monitor is unauthenticated or has its
    own password."""
    kept: Final = ((k, v) for k, v in connection_kwargs.items() if k != "credential_provider")
    provider: Final = connection_kwargs.get("credential_provider")
    username: Final = provider.username if isinstance(provider, RefreshingPasswordCredentialProvider) else None
    return dict(kept, password=sentinel_password, **({} if username is None else {"username": username}))


def _init_async_redis_sentinel(redis_kwargs) -> async_redis.Redis:
    sentinel_nodes: Final = redis_kwargs.get("sentinel_nodes")
    sentinel_password: Final = redis_kwargs.get("sentinel_password")
    service_name: Final = redis_kwargs.get("service_name")
    connection_kwargs: Final = _get_redis_sentinel_connection_kwargs(redis_kwargs)
    sentinel_kwargs: Final = _sentinel_auth_kwargs(connection_kwargs, sentinel_password)

    if not sentinel_nodes or not service_name:
        raise ValueError("Both 'sentinel_nodes' and 'service_name' are required for Redis Sentinel.")

    verbose_logger.debug("init_redis_sentinel: sentinel nodes are being initialized.")

    # Set up the Sentinel client
    sentinel: Final = async_redis.Sentinel(
        sentinel_nodes,
        sentinel_kwargs=sentinel_kwargs,
    )

    # Return the master instance for the given service

    return sentinel.master_for(service_name, **connection_kwargs)


def _credential_provider_from_connect_func(redis_connect_func: object | None) -> CredentialProvider | None:
    """Translate IAM callbacks for paths that need credentials during the standard handshake.

    Async connections cannot run blocking AUTH callbacks. Sync clusters authenticate before
    invoking the callback, so they also need the provider during the initial handshake.
    redis-py consults the provider for each connection, keeping token refresh intact.
    """
    gcp_service_account: Final = getattr(redis_connect_func, "_gcp_service_account", None)
    if gcp_service_account is not None:
        return GCPIAMCredentialProvider(gcp_service_account)

    azure_credential: Final = getattr(redis_connect_func, "_azure_credential", None)
    if azure_credential is not None:
        return AzureADCredentialProvider(azure_credential, username=os.environ.get("REDIS_USERNAME") or None)

    return None


def _credential_provider_auth_kwargs(redis_kwargs: dict[str, object]) -> dict:
    """Use a credential provider instead of an IAM callback and conflicting static credentials."""
    explicit_provider: Final = redis_kwargs.get("credential_provider")
    credential_provider: Final = (
        explicit_provider
        if explicit_provider is not None
        else _credential_provider_from_connect_func(redis_kwargs.get("redis_connect_func"))
    )
    if credential_provider is None:
        return redis_kwargs

    superseded: Final = frozenset({"redis_connect_func", "username", "password"})
    kept: Final = ((k, v) for k, v in redis_kwargs.items() if k not in superseded)
    return dict(kept, credential_provider=credential_provider)


def get_redis_client(
    **env_overrides: object,
) -> "redis.Redis[bytes] | redis.Redis[str] | redis.RedisCluster[bytes] | redis.RedisCluster[str]":
    redis_kwargs: Final = _get_redis_client_logic(**env_overrides)

    if "startup_nodes" in redis_kwargs:
        return init_redis_cluster(redis_kwargs)

    if "url" in redis_kwargs and redis_kwargs["url"] is not None:
        args: Final = _get_redis_url_kwargs()
        url_kwargs: Final = {}
        for arg in redis_kwargs:
            if arg in args:
                url_kwargs[arg] = redis_kwargs[arg]

        return redis.Redis.from_url(**url_kwargs)

    # Check for Redis Sentinel
    if "sentinel_nodes" in redis_kwargs and "service_name" in redis_kwargs:
        return _init_redis_sentinel(redis_kwargs)

    return redis.Redis(  # pyright: ignore[reportCallIssue]  # object-valued kwargs match no overload statically
        **redis_kwargs,  # pyright: ignore[reportArgumentType]  # allow-listed and coerced against this signature
    )


def get_redis_async_client(
    connection_pool: async_redis.BlockingConnectionPool | None = None,
    **env_overrides: object,
) -> async_redis.Redis | async_redis.RedisCluster:
    redis_kwargs: Final = _credential_provider_auth_kwargs(_get_redis_client_logic(**env_overrides))

    if "startup_nodes" in redis_kwargs:
        from redis.cluster import ClusterNode

        args = _get_redis_cluster_kwargs(async_redis.RedisCluster)
        cluster_kwargs: Final = {}
        for arg in redis_kwargs:
            if arg in args:
                cluster_kwargs[arg] = redis_kwargs[arg]

        new_startup_nodes: Final[list[ClusterNode]] = []

        for item in redis_kwargs["startup_nodes"]:
            new_startup_nodes.append(ClusterNode(**item))
        cluster_kwargs.pop("startup_nodes", None)
        cluster_kwargs.pop("redis_connect_func", None)

        # Default to a periodic health check + TCP keepalive so a connection silently dropped
        # by a cluster restart (e.g. ElastiCache Serverless maintenance) is revalidated and
        # reconnected before reuse instead of stalling in re-initialization; an explicit value
        # from config still wins.
        cluster_kwargs.setdefault("health_check_interval", REDIS_CLUSTER_HEALTH_CHECK_INTERVAL)
        cluster_kwargs.setdefault("socket_keepalive", True)

        # A single node's client-side timeout must reset only that node's connections,
        # not tear down the whole cluster client for every concurrent caller.
        from litellm.caching.redis_cluster_node_isolation import (
            get_litellm_async_redis_cluster_class,
        )

        async_redis_cluster_class: Final = get_litellm_async_redis_cluster_class()

        # Create async RedisCluster with IAM token as password if available
        cluster_client: Final = async_redis_cluster_class(
            startup_nodes=new_startup_nodes,
            **cluster_kwargs,
        )

        return cluster_client

    if "url" in redis_kwargs and redis_kwargs["url"] is not None:
        if connection_pool is not None:
            return async_redis.Redis(connection_pool=connection_pool)
        args = _get_redis_url_kwargs(client=async_redis.Redis)
        url_kwargs: Final = {}
        for arg in redis_kwargs:
            if arg in args:
                url_kwargs[arg] = redis_kwargs[arg]
            else:
                verbose_logger.debug(
                    "REDIS: ignoring argument: %s. Not an allowed async_redis.Redis.from_url arg.", arg
                )
        return async_redis.Redis.from_url(**url_kwargs)

    # Check for Redis Sentinel
    if "sentinel_nodes" in redis_kwargs and "service_name" in redis_kwargs:
        return _init_async_redis_sentinel(redis_kwargs)

    _pretty_print_redis_config(redis_kwargs=redis_kwargs)

    if connection_pool is not None:
        redis_kwargs["connection_pool"] = connection_pool

    return async_redis.Redis(
        **redis_kwargs,
    )


def _tls_only_settings(redis_kwargs: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(name for name in redis_kwargs if name.startswith("ssl_"))


def get_redis_connection_pool(
    **env_overrides: object,
) -> async_redis.BlockingConnectionPool | None:
    redis_kwargs: Final = _credential_provider_auth_kwargs(_get_redis_client_logic(**env_overrides))
    verbose_logger.debug("get_redis_connection_pool: redis_kwargs", redis_kwargs)

    if "startup_nodes" in redis_kwargs:
        return None

    if "url" in redis_kwargs and redis_kwargs["url"] is not None:
        allowed_args: Final = _get_redis_url_kwargs(client=async_redis.Redis)
        pool_kwargs: Final = {k: v for k, v in redis_kwargs.items() if k in allowed_args and k != "max_connections"}
        pool_kwargs["timeout"] = REDIS_CONNECTION_POOL_TIMEOUT
        pool_kwargs["url"] = redis_kwargs["url"]
        if "max_connections" in redis_kwargs:
            try:
                pool_kwargs["max_connections"] = int(redis_kwargs["max_connections"])
            except (TypeError, ValueError):
                verbose_logger.warning(
                    "REDIS: invalid max_connections value %r, ignoring",
                    redis_kwargs["max_connections"],
                )
        return async_redis.BlockingConnectionPool.from_url(**pool_kwargs)

    if redis_kwargs.pop("ssl", None):
        redis_kwargs["connection_class"] = async_redis.SSLConnection
    else:
        for tls_only_setting in _tls_only_settings(redis_kwargs):
            del redis_kwargs[tls_only_setting]
    return async_redis.BlockingConnectionPool(timeout=REDIS_CONNECTION_POOL_TIMEOUT, **redis_kwargs)


def _mask_for_display(masker: SensitiveDataMasker, redis_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return masker.mask_dict(redis_kwargs)


def _redis_kwargs_for_logging(redis_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: "<credential provider>"
        if key == "credential_provider" and value is not None
        else "<redis connect function>"
        if key == "redis_connect_func" and value is not None
        else value
        for key, value in redis_kwargs.items()
    }


def _pretty_print_redis_config(redis_kwargs: Mapping[str, object]) -> None:
    """Pretty print the Redis configuration using rich with sensitive data masking"""
    redis_kwargs_for_logging: Final = _redis_kwargs_for_logging(redis_kwargs)
    try:
        import logging

        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        if not verbose_logger.isEnabledFor(logging.DEBUG):
            return

        console: Final = Console()

        # Initialize the sensitive data masker
        masker = SensitiveDataMasker()

        # Mask sensitive data in redis_kwargs
        masked_redis_kwargs = _mask_for_display(masker, redis_kwargs_for_logging)

        # Create main panel title
        title: Final = Text("Redis Configuration", style="bold blue")

        # Create configuration table
        config_table: Final = Table(
            title="🔧 Redis Connection Parameters",
            show_header=True,
            header_style="bold magenta",
            title_justify="left",
        )
        config_table.add_column("Parameter", style="cyan", no_wrap=True)
        config_table.add_column("Value", style="yellow")

        # Add rows for each configuration parameter
        for key, value in masked_redis_kwargs.items():
            if value is not None:
                # Special handling for complex objects
                if isinstance(value, list):
                    if key == "startup_nodes" and value:
                        # Special handling for cluster nodes
                        value_str = f"[{len(value)} cluster nodes]"
                    elif key == "sentinel_nodes" and value:
                        # Special handling for sentinel nodes
                        value_str = f"[{len(value)} sentinel nodes]"
                    else:
                        value_str = str(value)
                else:
                    value_str = str(value)

                config_table.add_row(key, value_str)

        # Determine connection type
        connection_type = "Standard Redis"
        if masked_redis_kwargs.get("startup_nodes"):
            connection_type = "Redis Cluster"
        elif masked_redis_kwargs.get("sentinel_nodes"):
            connection_type = "Redis Sentinel"
        elif masked_redis_kwargs.get("url"):
            connection_type = "Redis (URL-based)"

        # Create connection type info
        info_table: Final = Table(
            title="📊 Connection Info",
            show_header=True,
            header_style="bold green",
            title_justify="left",
        )
        info_table.add_column("Property", style="cyan", no_wrap=True)
        info_table.add_column("Value", style="yellow")
        info_table.add_row("Connection Type", connection_type)

        # Print everything in a nice panel
        console.print("\n")
        console.print(Panel(title, border_style="blue"))
        console.print(info_table)
        console.print(config_table)
        console.print("\n")

    except ImportError:
        # Fallback to simple logging if rich is not available
        masker = SensitiveDataMasker()
        masked_redis_kwargs = _mask_for_display(masker, redis_kwargs_for_logging)
        verbose_logger.info("Redis configuration: %s", masked_redis_kwargs)
    except Exception as e:
        verbose_logger.error("Error pretty printing Redis configuration: %s", e)
