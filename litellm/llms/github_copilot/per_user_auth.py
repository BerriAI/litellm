"""Per-user GitHub Copilot OAuth sessions and the device-flow helpers the proxy
endpoints use to establish those connections. The shared device login
(Authenticator) is never touched on the per-user path.
"""

import asyncio
import hmac
import threading
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import (
    Final,
    Literal,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # casts pin the untyped litellm clients/caches to the local Protocols
)
from urllib.parse import urlparse

import httpx
from pydantic import ConfigDict, SecretStr, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import (
    GITHUB_COPILOT_AUTH_TYPE_KEY,
    GITHUB_COPILOT_HOST_KEY,
    GITHUB_COPILOT_NOT_CONNECTED_ERROR_TYPE,
    GITHUB_COPILOT_PER_USER_AUTH_TYPE,
    GITHUB_COPILOT_USER_SESSION_TTL_SECONDS,
)
from litellm.exceptions import (
    APIConnectionError,
    BadRequestError,
    CallerCredentialAuthenticationError,
    CallerCredentialRateLimitError,
    ServiceUnavailableError,
)

from .authenticator import github_api_headers
from .common_utils import COPILOT_CLI_INTEGRATION_ID, custom_github_app_hint, get_copilot_default_headers
from .github_host import (
    GithubHostEndpoints,
    github_host_endpoints,
    normalized_github_host,
)

GITHUB_COPILOT_USER_SESSION_KWARG_KEY: Final = "github_copilot_user_session"
_LLM_PROVIDER: Final = "github_copilot"
_DEVICE_FLOW_SCOPE: Final = "read:user"
_SESSION_CACHE_MAX_SIZE: Final = 1000
_SYNC_LOCK_COUNT: Final = 64


class _SessionCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, ttl: float | None = None) -> object: ...

    def delete_cache(self, key: str) -> object: ...


class _SyncGetClient(Protocol):
    def get(
        self,
        url: str,
        params: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        headers: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
    ) -> httpx.Response: ...


class _AsyncGitHubClient(Protocol):
    async def get(
        self,
        url: str,
        params: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        headers: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
    ) -> httpx.Response: ...

    async def post(
        self,
        url: str,
        data: dict[str, str] | str | bytes | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        json: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        params: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
        headers: dict[str, str] | None = None,  # mutable-ok: mirrors the untyped client's dict parameters
    ) -> httpx.Response: ...


_SESSION_CACHE: Final = cast(  # cast-ok: pins the untyped module cache to _SessionCache
    _SessionCache,
    InMemoryCache(
        max_size_in_memory=_SESSION_CACHE_MAX_SIZE,
        default_ttl=GITHUB_COPILOT_USER_SESSION_TTL_SECONDS,
    ),
)
_RESOLVE_LOCKS: Final = tuple(threading.Lock() for _ in range(_SYNC_LOCK_COUNT))
_IN_FLIGHT: Final[  # mutable-ok: single-flight dedup registry mutated under its own locking
    dict[str, tuple[str, "asyncio.Future[GithubCopilotUserSession]"]]
] = {}


@with_config(ConfigDict(extra="allow", strict=True))
class _CopilotUserPayload(TypedDict):
    access_type_sku: ReadOnly[NotRequired[object]]
    chat_enabled: ReadOnly[NotRequired[object]]
    endpoints: ReadOnly[NotRequired[object]]


@with_config(ConfigDict(extra="allow", strict=True))
class _DeviceCodePayload(TypedDict):
    device_code: ReadOnly[str]
    user_code: ReadOnly[str]
    verification_uri: ReadOnly[str]
    expires_in: ReadOnly[object]
    interval: ReadOnly[object]


@with_config(ConfigDict(extra="allow", strict=True))
class _AccessTokenPollPayload(TypedDict):
    access_token: ReadOnly[NotRequired[str]]
    error: ReadOnly[NotRequired[object]]
    error_description: ReadOnly[NotRequired[object]]
    interval: ReadOnly[NotRequired[object]]


@with_config(ConfigDict(extra="allow", strict=True))
class _CopilotEndpointsPayload(TypedDict):
    api: ReadOnly[NotRequired[object]]


@with_config(ConfigDict(extra="allow", strict=True))
class _GithubUserPayload(TypedDict):
    login: ReadOnly[str]


_COPILOT_USER: Final = TypeAdapter(_CopilotUserPayload)
_DEVICE_CODE: Final = TypeAdapter(_DeviceCodePayload)
_ACCESS_TOKEN_POLL: Final = TypeAdapter(_AccessTokenPollPayload)
_GITHUB_USER: Final = TypeAdapter(_GithubUserPayload)
_COPILOT_ENDPOINTS: Final = TypeAdapter(_CopilotEndpointsPayload)
_CACHED_SESSION_ENTRY: Final = TypeAdapter(tuple[str, str, str, float])


@dataclass(frozen=True, slots=True, repr=False, init=False)
class GithubCopilotUserSession:
    """Resolved caller or App credentials, never accepted from request JSON."""

    _token: SecretStr = field(repr=False)
    api_base: str
    is_app: bool = False

    def __init__(self, token: str, api_base: str, is_app: bool = False) -> None:
        object.__setattr__(self, "_token", SecretStr(token))
        object.__setattr__(self, "api_base", api_base)
        object.__setattr__(self, "is_app", is_app)

    @property
    def token(self) -> str:
        return self._token.get_secret_value()

    @property
    def integration_id(self) -> str | None:
        return COPILOT_CLI_INTEGRATION_ID if self.is_app else None

    def __repr__(self) -> str:
        return f"GithubCopilotUserSession(api_base={self.api_base!r}, token=REDACTED)"

    __str__ = __repr__


@dataclass(frozen=True, slots=True)
class GithubCopilotDeviceFlowStart:
    device_code: str = field(repr=False)
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


DeviceFlowPollStatus: TypeAlias = Literal["pending", "slow_down", "expired", "denied", "connected"]


@dataclass(frozen=True, slots=True)
class GithubCopilotDeviceFlowPoll:
    status: DeviceFlowPollStatus
    interval: int | None = None
    access_token: str | None = field(default=None, repr=False)


def validated_copilot_api_base(endpoints_api: object, endpoints: GithubHostEndpoints) -> str:
    if not isinstance(endpoints_api, str):
        return endpoints.default_copilot_api_base
    try:
        parsed: Final = urlparse(endpoints_api)
        port: Final = parsed.port
    except ValueError:
        return endpoints.default_copilot_api_base
    hostname: Final = (parsed.hostname or "").lower()
    if (
        parsed.scheme.lower() != "https"
        or not (
            hostname in endpoints.copilot_api_hosts
            or (endpoints.copilot_api_host_suffix is not None and hostname.endswith(endpoints.copilot_api_host_suffix))
        )
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        return endpoints.default_copilot_api_base
    return endpoints_api.rstrip("/")


def github_copilot_host_endpoints(credential_name: str) -> GithubHostEndpoints:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    credential: Final = CredentialAccessor.find_credential(credential_name)
    host_raw: Final[object] = (
        credential.credential_values.get(GITHUB_COPILOT_HOST_KEY) if credential is not None else None
    )
    host: Final = normalized_github_host(host_raw)
    if host is None:
        raise BadRequestError(
            message=f"Credential '{credential_name}' has an invalid {GITHUB_COPILOT_HOST_KEY}",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    return github_host_endpoints(host)


def _session_cache_key(user_id: str, credential_name: str, github_host: str) -> str:
    return f"{user_id}\x00{credential_name}\x00{github_host}"


def evict_copilot_user_session(user_id: str, credential_name: str, github_host: str) -> None:
    _SESSION_CACHE.delete_cache(_session_cache_key(user_id, credential_name, github_host))


def _cached_session(cache_key: str, github_token: str) -> GithubCopilotUserSession | None:
    cached: Final[object] = _SESSION_CACHE.get_cache(cache_key)
    try:
        cached_github_token, token, api_base, expires_at = _CACHED_SESSION_ENTRY.validate_python(cached)
    except ValidationError:
        return None
    if not hmac.compare_digest(cached_github_token, github_token):
        return None
    if expires_at <= time.time():
        return None
    return GithubCopilotUserSession(token=token, api_base=api_base)


def _cache_session(cache_key: str, github_token: str, session: GithubCopilotUserSession, expires_at: float) -> None:
    ttl: Final = expires_at - time.time()
    if ttl <= 0:
        return
    _SESSION_CACHE.set_cache(cache_key, (github_token, session.token, session.api_base, expires_at), ttl=ttl)


class GithubCopilotNotConnectedError(CallerCredentialAuthenticationError):
    logged_error_class: Final = "CallerCredentialAuthenticationError"
    prometheus_exception_class_name: Final = "Github_copilot.CallerCredentialAuthenticationError"

    def __init__(self, message: str) -> None:
        super().__init__(message=message, llm_provider=_LLM_PROVIDER, model="")
        self.type = GITHUB_COPILOT_NOT_CONNECTED_ERROR_TYPE


def _reject_connection(credential_name: str) -> GithubCopilotNotConnectedError:
    return GithubCopilotNotConnectedError(
        f"GitHub rejected the GitHub Copilot connection for credential '{credential_name}'. "
        f"Reconnect GitHub Copilot for credential '{credential_name}' in the LiteLLM UI (LLM Credentials)"
    )


def _session_from_response(
    response: httpx.Response,
    github_token: str,
    credential_name: str,
    cache_key: str,
    endpoints: GithubHostEndpoints,
) -> GithubCopilotUserSession:
    if response.status_code in (401, 403, 404):
        _SESSION_CACHE.delete_cache(cache_key)
        raise _reject_connection(credential_name)
    if response.status_code == 429:
        raise CallerCredentialRateLimitError(
            message="GitHub rate limited the GitHub Copilot user lookup",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    if not response.is_success:
        raise ServiceUnavailableError(
            message=f"GitHub Copilot user lookup failed with status {response.status_code}",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    try:
        payload: Final = _COPILOT_USER.validate_python(response.json())
    except Exception as e:
        raise ServiceUnavailableError(
            message="GitHub Copilot user lookup returned an invalid response",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e

    if payload.get("chat_enabled") is False or payload.get("access_type_sku") == "no_access":
        _SESSION_CACHE.delete_cache(cache_key)
        raise _reject_connection(credential_name)

    api_base: Final = validated_copilot_api_base(_endpoints_api(payload.get("endpoints")), endpoints)
    session: Final = GithubCopilotUserSession(token=github_token, api_base=api_base)
    _cache_session(cache_key, github_token, session, time.time() + GITHUB_COPILOT_USER_SESSION_TTL_SECONDS)
    return session


def _endpoints_api(payload_endpoints: object) -> object:
    if not isinstance(payload_endpoints, Mapping):
        return None
    return _COPILOT_ENDPOINTS.validate_python(payload_endpoints).get("api")


def _to_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw)
    if isinstance(raw, str):
        try:
            return int(raw)
        except ValueError:
            return 0
    return 0


def _do_resolve(
    github_token: str,
    credential_name: str,
    cache_key: str,
    endpoints: GithubHostEndpoints,
) -> GithubCopilotUserSession:
    import litellm

    try:
        client: Final = cast(  # cast-ok: pins the untyped litellm client to the local Protocol
            _SyncGetClient, litellm.module_level_client
        )
        response: Final = client.get(
            endpoints.copilot_user_url,
            headers=github_api_headers(github_token),
        )
    except Exception as e:
        raise APIConnectionError(
            message="GitHub Copilot user lookup request failed",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    return _session_from_response(response, github_token, credential_name, cache_key, endpoints)


def _new_async_github_client() -> _AsyncGitHubClient:
    from litellm.llms.custom_httpx import http_handler

    return cast(  # cast-ok: pins the untyped litellm client factory to the local Protocol
        Callable[[str], _AsyncGitHubClient],
        http_handler.get_async_httpx_client,
    )(_LLM_PROVIDER)


async def _do_aresolve(
    github_token: str,
    credential_name: str,
    cache_key: str,
    endpoints: GithubHostEndpoints,
) -> GithubCopilotUserSession:
    client: Final = _new_async_github_client()
    try:
        response: Final = await client.get(
            endpoints.copilot_user_url,
            headers=github_api_headers(github_token),
        )
    except Exception as e:
        raise APIConnectionError(
            message="GitHub Copilot user lookup request failed",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    return _session_from_response(response, github_token, credential_name, cache_key, endpoints)


def resolve_copilot_user_session(
    user_id: str,
    github_token: str,
    credential_name: str,
    endpoints: GithubHostEndpoints,
) -> GithubCopilotUserSession:
    cache_key: Final = _session_cache_key(user_id, credential_name, endpoints.host)
    cached: Final = _cached_session(cache_key, github_token)
    if cached is not None:
        return cached
    lock: Final = _RESOLVE_LOCKS[hash(cache_key) % _SYNC_LOCK_COUNT]
    with lock:
        rechecked: Final = _cached_session(cache_key, github_token)
        if rechecked is not None:
            return rechecked
        return _do_resolve(github_token, credential_name, cache_key, endpoints)


async def aresolve_copilot_user_session(
    user_id: str,
    github_token: str,
    credential_name: str,
    endpoints: GithubHostEndpoints,
) -> GithubCopilotUserSession:
    cache_key: Final = _session_cache_key(user_id, credential_name, endpoints.host)
    cached: Final = _cached_session(cache_key, github_token)
    if cached is not None:
        return cached
    loop: Final = asyncio.get_running_loop()
    in_flight_entry: Final = _IN_FLIGHT.get(cache_key)
    if in_flight_entry is not None:
        in_flight_token, in_flight = in_flight_entry
        if not hmac.compare_digest(in_flight_token, github_token):
            return await _do_aresolve(github_token, credential_name, cache_key, endpoints)
        if not in_flight.done() and in_flight.get_loop() is loop:
            return await asyncio.shield(in_flight)
    future: Final = loop.create_future()
    entry: Final = (github_token, future)
    _IN_FLIGHT[cache_key] = entry
    try:
        session: Final = await _do_aresolve(github_token, credential_name, cache_key, endpoints)
    except BaseException as e:
        if not future.done():
            future.set_exception(e)
            future.exception()  # consume so unawaited waiters do not log "exception was never retrieved"
        raise
    else:
        if not future.done():
            future.set_result(session)
        return session
    finally:
        if _IN_FLIGHT.get(cache_key) is entry:
            _IN_FLIGHT.pop(cache_key, None)


async def astart_device_flow(endpoints: GithubHostEndpoints) -> GithubCopilotDeviceFlowStart:
    client: Final = _new_async_github_client()
    try:
        response: Final = await client.post(
            endpoints.device_code_url,
            headers=github_api_headers(),
            json={"client_id": endpoints.client_id, "scope": _DEVICE_FLOW_SCOPE},
        )
    except httpx.HTTPStatusError as e:
        raise ServiceUnavailableError(
            message=f"GitHub device flow start failed with status {e.response.status_code}",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    except Exception as e:
        raise APIConnectionError(
            message="GitHub device flow start request failed",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    try:
        payload: Final = _DEVICE_CODE.validate_python(response.json())
    except Exception as e:
        raise ServiceUnavailableError(
            message="GitHub device flow start returned an invalid response",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    return GithubCopilotDeviceFlowStart(
        device_code=payload["device_code"],
        user_code=payload["user_code"],
        verification_uri=payload["verification_uri"],
        expires_in=_to_int(payload["expires_in"]),
        interval=_to_int(payload["interval"]),
    )


async def apoll_device_flow(device_code: str, endpoints: GithubHostEndpoints) -> GithubCopilotDeviceFlowPoll:
    client: Final = _new_async_github_client()
    try:
        response: Final = await client.post(
            endpoints.access_token_url,
            headers=github_api_headers(),
            json={
                "client_id": endpoints.client_id,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
        )
    except httpx.HTTPStatusError as e:
        return _poll_payload_from_response(e.response)
    except Exception as e:
        raise APIConnectionError(
            message="GitHub device flow poll request failed",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    return _poll_payload_from_response(response)


def _poll_payload_from_response(response: httpx.Response) -> GithubCopilotDeviceFlowPoll:
    if not response.is_success:
        raise ServiceUnavailableError(
            message=f"GitHub device flow poll failed with status {response.status_code}",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    try:
        payload: Final = _ACCESS_TOKEN_POLL.validate_python(response.json())
    except Exception as e:
        raise ServiceUnavailableError(
            message="GitHub device flow poll returned an invalid response",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e

    access_token: Final = payload.get("access_token")
    if isinstance(access_token, str) and access_token:
        return GithubCopilotDeviceFlowPoll(status="connected", access_token=access_token)

    error: Final = payload.get("error")
    raw_interval: Final = payload.get("interval")
    interval: Final = _to_int(raw_interval) or None
    match error:
        case "authorization_pending":
            return GithubCopilotDeviceFlowPoll(status="pending", interval=interval)
        case "slow_down":
            return GithubCopilotDeviceFlowPoll(status="slow_down", interval=interval)
        case "expired_token":
            return GithubCopilotDeviceFlowPoll(status="expired", interval=interval)
        case "access_denied":
            return GithubCopilotDeviceFlowPoll(status="denied", interval=interval)
        case _:
            raise ServiceUnavailableError(
                message="GitHub device flow poll returned an unrecognized error",
                llm_provider=_LLM_PROVIDER,
                model="",
            )


async def afetch_github_login(github_token: str, endpoints: GithubHostEndpoints) -> str:
    client: Final = _new_async_github_client()
    try:
        response: Final = await client.get(
            endpoints.user_url,
            headers=github_api_headers(github_token),
        )
    except Exception as e:
        raise APIConnectionError(
            message="GitHub user lookup request failed",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    if not response.is_success:
        raise ServiceUnavailableError(
            message=f"GitHub user lookup failed with status {response.status_code}",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    try:
        payload: Final = _GITHUB_USER.validate_python(response.json())
    except Exception as e:
        raise ServiceUnavailableError(
            message="GitHub user lookup returned an invalid response",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    return payload["login"]


async def acheck_copilot_seat(
    user_id: str,
    github_token: str,
    credential_name: str,
    endpoints: GithubHostEndpoints,
) -> GithubCopilotUserSession:
    session: Final = await aresolve_copilot_user_session(
        user_id=user_id,
        github_token=github_token,
        credential_name=credential_name,
        endpoints=endpoints,
    )
    client: Final = _new_async_github_client()
    models_url: Final = f"{session.api_base}/models"
    try:
        response: Final = await client.get(
            models_url,
            headers=get_copilot_default_headers(session.token),
        )
    except Exception as e:
        raise APIConnectionError(
            message="GitHub Copilot models check request failed",
            llm_provider=_LLM_PROVIDER,
            model="",
        ) from e
    if response.status_code in (401, 403, 404):
        _SESSION_CACHE.delete_cache(_session_cache_key(user_id, credential_name, endpoints.host))
        raise _reject_connection(credential_name)
    if response.status_code == 429:
        raise CallerCredentialRateLimitError(
            message="GitHub rate limited the GitHub Copilot models check",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    if not response.is_success:
        raise ServiceUnavailableError(
            message=f"GitHub Copilot models check failed with status {response.status_code}",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    return session


def github_copilot_auth_mode(litellm_credential_name: object, auth_type_value: object) -> bool:
    """Whether this call runs in per-user mode. A resolved credential's stored
    ``credential_values`` are the only authority once a credential is named and
    found; the request's own ``github_copilot_auth_type`` can never flip the
    mode either way on a named credential."""
    if isinstance(litellm_credential_name, str) and litellm_credential_name:
        from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

        credential: Final = CredentialAccessor.find_credential(litellm_credential_name)
        if credential is not None:
            return credential.credential_values.get(GITHUB_COPILOT_AUTH_TYPE_KEY) == GITHUB_COPILOT_PER_USER_AUTH_TYPE
        return auth_type_value == GITHUB_COPILOT_PER_USER_AUTH_TYPE
    if auth_type_value == GITHUB_COPILOT_PER_USER_AUTH_TYPE:
        raise BadRequestError(
            message=f"{GITHUB_COPILOT_AUTH_TYPE_KEY} {GITHUB_COPILOT_PER_USER_AUTH_TYPE} requires litellm_credential_name",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    return False


def _connect_message(credential_name: str, problem: str | None = None) -> str:
    reason: Final = f"{problem} " if problem else ""
    return (
        f"{reason}Connect GitHub Copilot for credential '{credential_name}' in the LiteLLM UI (LLM Credentials), "
        f"or run: lite --base-url <proxy URL> --api-key <this key> credentials connect {credential_name}"
    )


def _connect_error(credential_name: str, problem: str | None = None) -> GithubCopilotNotConnectedError:
    return GithubCopilotNotConnectedError(_connect_message(credential_name, problem))


def _object_mapping(value: object) -> Mapping[object, object] | None:
    return (
        cast(Mapping[object, object], value)  # cast-ok: value is Mapping-checked at runtime
        if isinstance(value, Mapping)
        else None
    )


@dataclass(frozen=True, slots=True)
class _StoredUserConnection:
    user_id: object
    credentials: Mapping[object, object] | None
    connection: Mapping[object, object] | None


def _stored_user_connection(kwargs: Mapping[str, object], credential_name: object) -> _StoredUserConnection:
    secret_fields: Final = _object_mapping(kwargs.get("secret_fields"))
    credentials: Final = (
        _object_mapping(secret_fields.get("user_provider_credentials")) if secret_fields is not None else None
    )
    return _StoredUserConnection(
        user_id=secret_fields.get("user_provider_credentials_user_id") if secret_fields is not None else None,
        credentials=credentials,
        connection=_object_mapping(credentials.get(credential_name)) if credentials is not None else None,
    )


def github_copilot_account_in_use(kwargs: Mapping[str, object]) -> str:
    session: Final = github_copilot_user_session_from(kwargs)
    credential_name: Final[object] = kwargs.get("litellm_credential_name")
    if session is None:
        return "the GitHub account this LiteLLM proxy signed in to GitHub Copilot with"
    if session.is_app:
        return f"the GitHub App installation on LiteLLM credential '{credential_name}'"
    stored: Final = _stored_user_connection(kwargs, credential_name)
    github_login: Final[object] = stored.connection.get("github_login") if stored.connection is not None else None
    owner: Final = f"LiteLLM user '{stored.user_id}'" if isinstance(stored.user_id, str) and stored.user_id else "you"
    if isinstance(github_login, str) and github_login:
        return f"GitHub account '{github_login}', which {owner} connected for LiteLLM credential '{credential_name}'"
    return f"the GitHub account {owner} connected for LiteLLM credential '{credential_name}'"


def github_copilot_sign_in_app_hint(kwargs: Mapping[str, object]) -> str:
    session: Final = github_copilot_user_session_from(kwargs)
    hint: Final = None if session is not None and session.is_app else custom_github_app_hint()
    return "" if hint is None else f" {hint}"


def _caller_connection(
    kwargs: Mapping[str, object],
    credential_name: str,
    endpoints: GithubHostEndpoints,
) -> tuple[str, str]:
    stored: Final = _stored_user_connection(kwargs, credential_name)
    user_id: Final = stored.user_id
    credentials: Final = stored.credentials
    connection: Final = stored.connection
    token: Final[object] = connection.get("access_token") if connection is not None else None
    github_host: Final = normalized_github_host(connection.get("github_host") if connection is not None else None)
    if not isinstance(user_id, str) or not user_id:
        raise CallerCredentialAuthenticationError(
            message=_connect_message(
                credential_name,
                "This LiteLLM key is not assigned to a LiteLLM user. Use a key that belongs to your own user.",
            ),
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    if credentials is None:
        raise CallerCredentialAuthenticationError(
            message=(
                f"LiteLLM could not load the stored GitHub Copilot connections for user '{user_id}'. "
                "Check the proxy logs for the database error and retry."
            ),
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    if not isinstance(token, str) or not token:
        raise _connect_error(
            credential_name,
            f"User '{user_id}' (the owner of this key) has not connected GitHub Copilot for '{credential_name}'.",
        )
    if github_host != endpoints.host:
        raise _connect_error(
            credential_name,
            f"User '{user_id}' connected GitHub Copilot on '{github_host}', but '{credential_name}' uses "
            f"'{endpoints.host}'.",
        )
    return user_id, token


def _params_value(source: object, key: str) -> object:
    if isinstance(source, Mapping):
        return cast(Mapping[object, object], source).get(key)  # cast-ok: isinstance above, Mapping values are object
    return getattr(source, key, None)


def github_copilot_per_user_credential_name(litellm_params: object) -> str | None:
    """The credential name iff these litellm_params select per-user mode."""
    credential_name: Final[object] = _params_value(litellm_params, "litellm_credential_name")
    auth_type: Final[object] = _params_value(litellm_params, GITHUB_COPILOT_AUTH_TYPE_KEY)
    if not github_copilot_auth_mode(credential_name, auth_type):
        return None
    return credential_name if isinstance(credential_name, str) else ""


def github_copilot_user_session_from(source: object) -> GithubCopilotUserSession | None:
    if source is None:
        return None
    candidate: Final = (
        cast(Mapping[object, object], source).get(  # cast-ok: value is Mapping-checked or dict-shaped at runtime
            GITHUB_COPILOT_USER_SESSION_KWARG_KEY
        )
        if isinstance(source, Mapping)
        else getattr(source, GITHUB_COPILOT_USER_SESSION_KWARG_KEY, None)
    )
    return candidate if isinstance(candidate, GithubCopilotUserSession) else None


def require_github_copilot_user_session(litellm_params: object) -> GithubCopilotUserSession | None:
    """The attached session, or None for shared mode. Per-user params with no
    attached session only reach here via paths that skipped the attach step, so
    they get the same not-connected 401 instead of the shared device login."""
    session: Final = github_copilot_user_session_from(litellm_params)
    if session is not None:
        return session
    from .app_auth import app_config

    if app_config(litellm_params) is not None:
        raise BadRequestError(
            message="GitHub App authentication requires a resolved installation session.",
            llm_provider=_LLM_PROVIDER,
            model="",
        )
    credential_name: Final = github_copilot_per_user_credential_name(litellm_params)
    if credential_name is not None:
        raise _connect_error(credential_name)
    return None


def is_github_copilot_per_user_request(kwargs: object) -> bool:
    """True when this call carries a resolved per-user Copilot session, meaning it
    must bypass the shared response cache (cache keys ignore caller identity).
    The session kwarg is attached in ``utils.wrapper``/``wrapper_async`` after
    ``load_credentials_from_list``, before the cache lookup runs."""
    session: Final = github_copilot_user_session_from(kwargs)
    return session is not None and not session.is_app


def _without_authorization(headers: Mapping[str, object], integration_id: str | None = None) -> dict[str, object]:
    protected: Final = frozenset({"authorization", "copilot-integration-id"} if integration_id else {"authorization"})
    return {k: v for k, v in headers.items() if k.lower() not in protected}


def _str_keyed_mapping(value: object) -> Mapping[str, object] | None:
    return (
        cast("Mapping[str, object]", value)  # cast-ok: request mappings are str-keyed
        if isinstance(value, Mapping)
        else None
    )


def _strip_caller_authorization(
    kwargs: dict[str, object],  # mutable-ok: kwargs is the request mutation channel
    integration_id: str | None = None,
) -> None:
    """Once a per-user session is attached, its token owns Authorization on the
    wire. Caller-supplied bearer headers would be re-merged by the HTTP handler
    after the transformations run, so they are rebuilt here without any
    Authorization key; the caller's mappings are left untouched."""
    for key in ("extra_headers", "headers"):
        value = kwargs.get(key)
        if isinstance(value, Mapping):
            stripped = _without_authorization(
                cast("Mapping[str, object]", value),  # cast-ok: Mapping-checked request header dict
                integration_id,
            )
            if len(stripped) != len(
                cast("Mapping[object, object]", value)  # cast-ok: Mapping-checked request header dict
            ):
                kwargs[key] = stripped  # rebind-ok: kwargs is the request mutation channel
    optional_params: Final = kwargs.get("optional_params")
    if isinstance(optional_params, dict):
        eh: Final = _str_keyed_mapping(
            cast("dict[str, object]", optional_params).get(  # cast-ok: optional_params is a plain str-keyed dict
                "extra_headers"
            )
        )
        if eh is not None:
            kwargs["optional_params"] = {  # rebind-ok: kwargs is the request mutation channel
                **optional_params,
                "extra_headers": _without_authorization(eh, integration_id),
            }
    litellm_params: Final = kwargs.get("litellm_params")
    if isinstance(litellm_params, dict):
        eh2: Final = _str_keyed_mapping(
            cast("dict[str, object]", litellm_params).get(  # cast-ok: litellm_params is a plain str-keyed dict
                "extra_headers"
            )
        )
        if eh2 is not None:
            kwargs["litellm_params"] = {  # rebind-ok: kwargs is the request mutation channel
                **litellm_params,
                "extra_headers": _without_authorization(eh2, integration_id),
            }


def attach_github_copilot_user_session(
    kwargs: dict[str, object],  # mutable-ok: kwargs is the request mutation channel
) -> None:
    from .app_auth import APP_TOKEN_MANAGER, app_config

    config: Final = app_config(kwargs)
    if config is not None:
        app_session: Final = APP_TOKEN_MANAGER.resolve(config)
        kwargs[GITHUB_COPILOT_USER_SESSION_KWARG_KEY] = app_session  # rebind-ok: kwargs is the request mutation channel
        _strip_caller_authorization(kwargs, app_session.integration_id)
        return
    credential_name_obj: Final[object] = kwargs.get("litellm_credential_name")
    auth_type_obj: Final[object] = kwargs.get(GITHUB_COPILOT_AUTH_TYPE_KEY)
    if not github_copilot_auth_mode(credential_name_obj, auth_type_obj):
        return
    if isinstance(kwargs.get(GITHUB_COPILOT_USER_SESSION_KWARG_KEY), GithubCopilotUserSession):
        return
    credential_name: Final = credential_name_obj if isinstance(credential_name_obj, str) else ""
    endpoints: Final = github_copilot_host_endpoints(credential_name)
    user_id, github_token = _caller_connection(kwargs, credential_name, endpoints)
    session: Final = resolve_copilot_user_session(
        user_id=user_id,
        github_token=github_token,
        credential_name=credential_name,
        endpoints=endpoints,
    )
    kwargs[GITHUB_COPILOT_USER_SESSION_KWARG_KEY] = session  # rebind-ok: kwargs is the request mutation channel
    _strip_caller_authorization(kwargs)


# /v1/messages ignores a caller-supplied api_base so the Copilot token never goes to a caller-chosen URL
_ANTHROPIC_MESSAGES_CALL_TYPE: Final = "anthropic_messages"


def _uses_shared_login_endpoint_lookup(kwargs: Mapping[str, object], model: object, call_type: str | None) -> bool:
    from .app_auth import app_config

    is_github_copilot: Final = kwargs.get("custom_llm_provider") == _LLM_PROVIDER or (
        isinstance(model, str) and model.startswith(f"{_LLM_PROVIDER}/")
    )
    return (
        is_github_copilot
        and (call_type == _ANTHROPIC_MESSAGES_CALL_TYPE or not (kwargs.get("api_base") or kwargs.get("base_url")))
        and app_config(kwargs) is None
        and not github_copilot_auth_mode(
            kwargs.get("litellm_credential_name"), kwargs.get(GITHUB_COPILOT_AUTH_TYPE_KEY)
        )
    )


@asynccontextmanager
async def github_copilot_shared_login_api_base(
    kwargs: Mapping[str, object], model: object, call_type: str | None = None
) -> AsyncGenerator[None, None]:
    """Resolve the shared login's Copilot endpoint off the event loop for the enclosed call."""
    if not _uses_shared_login_endpoint_lookup(kwargs, model if model is not None else kwargs.get("model"), call_type):
        yield
        return
    from .authenticator import Authenticator

    async with Authenticator().apinned_api_base():
        yield


async def aattach_github_copilot_user_session(
    kwargs: dict[str, object],  # mutable-ok: kwargs is the request mutation channel
) -> None:
    from .app_auth import APP_TOKEN_MANAGER, app_config

    config: Final = app_config(kwargs)
    if config is not None:
        app_session: Final = await APP_TOKEN_MANAGER.aresolve(config)
        kwargs[GITHUB_COPILOT_USER_SESSION_KWARG_KEY] = app_session  # rebind-ok: kwargs is the request mutation channel
        _strip_caller_authorization(kwargs, app_session.integration_id)
        return
    credential_name_obj: Final[object] = kwargs.get("litellm_credential_name")
    auth_type_obj: Final[object] = kwargs.get(GITHUB_COPILOT_AUTH_TYPE_KEY)
    if not github_copilot_auth_mode(credential_name_obj, auth_type_obj):
        return
    if isinstance(kwargs.get(GITHUB_COPILOT_USER_SESSION_KWARG_KEY), GithubCopilotUserSession):
        return
    credential_name: Final = credential_name_obj if isinstance(credential_name_obj, str) else ""
    endpoints: Final = github_copilot_host_endpoints(credential_name)
    user_id, github_token = _caller_connection(kwargs, credential_name, endpoints)
    session: Final = await aresolve_copilot_user_session(
        user_id=user_id,
        github_token=github_token,
        credential_name=credential_name,
        endpoints=endpoints,
    )
    kwargs[GITHUB_COPILOT_USER_SESSION_KWARG_KEY] = session  # rebind-ok: kwargs is the request mutation channel
    _strip_caller_authorization(kwargs)
