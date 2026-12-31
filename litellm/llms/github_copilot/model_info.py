"""Dynamic GitHub Copilot model catalog discovery for per-user OAuth, GitHub App, and shared logins."""

import hashlib
import os
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    Annotated,
    Final,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # pins the untyped InMemoryCache of timed-out GitHub hosts to _HostCooldowns
)

import httpx
from pydantic import BaseModel, BeforeValidator, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.exceptions import (
    APIConnectionError,
    BadRequestError,
    CallerCredentialAuthenticationError,
    DeploymentCredentialAuthenticationError,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo
from litellm.llms.custom_httpx.http_handler import HTTPHandler, get_httpx_client
from litellm.types.llms.openai import AllMessageValues

from .app_auth import APP_TOKEN_MANAGER, AppConfig, AppTokenManager, app_config
from .authenticator import Authenticator
from .common_utils import (
    DEFAULT_GITHUB_COPILOT_API_BASE,
    get_copilot_default_headers,
    pin_session_authorization,
    with_caller_headers,
)
from .github_host import GithubHostEndpoints, normalized_github_host, shared_login_github_host
from .per_user_auth import (
    evict_copilot_user_session,
    github_copilot_host_endpoints,
    github_copilot_per_user_credential_name,
    resolve_copilot_user_session,
)

MODEL_PREFIX: Final = "github_copilot/"
LIST_MODELS_TIMEOUT_SECONDS: Final = 10.0
_AUTH_REJECTED_STATUSES: Final = frozenset({401, 403, 404})
GITHUB_TIMEOUT_COOLDOWN_SECONDS: Final = 30


class _HostCooldowns(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: bool, ttl: float | None = None) -> object: ...


_TIMED_OUT_HOSTS: Final[_HostCooldowns] = cast(  # cast-ok: [LIT006] InMemoryCache methods lack type stubs
    _HostCooldowns,
    InMemoryCache(max_size_in_memory=256, default_ttl=GITHUB_TIMEOUT_COOLDOWN_SECONDS),
)
_EXTRA_HEADERS: Final = TypeAdapter(Mapping[str, str])


@dataclass(frozen=True, slots=True)
class GithubCopilotListingCaller:
    """Caller identity and decrypted per-user Copilot connections scoped to one model-listing call."""

    user_id: str
    connections: Mapping[str, Mapping[str, str]] = field(repr=False)


_LISTING_CALLER: Final[ContextVar[GithubCopilotListingCaller | None]] = ContextVar(
    "github_copilot_listing_caller", default=None
)


@contextmanager
def github_copilot_listing_caller(caller: GithubCopilotListingCaller | None) -> Generator[None, None, None]:
    token: Final = _LISTING_CALLER.set(caller)
    try:
        yield
    finally:
        _LISTING_CALLER.reset(token)


class _CopilotModelCapabilities(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    type: str | None = None


class _CopilotModelEntry(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str
    model_picker_enabled: bool | None = None
    capabilities: Annotated[_CopilotModelCapabilities | None, BeforeValidator(as_str_mapping)] = None


def _is_listed_chat_model(entry: _CopilotModelEntry) -> bool:
    if not entry.id or entry.model_picker_enabled is False:
        return False
    cap_type: Final = entry.capabilities.type if entry.capabilities is not None else None
    return cap_type is None or cap_type == "chat"


def _valid_chat_model_ids(raw_entries: Sequence[object]) -> Iterator[str]:
    for raw_entry in raw_entries:
        try:
            entry = _CopilotModelEntry.model_validate(raw_entry)
        except ValidationError:
            continue
        if _is_listed_chat_model(entry):
            yield f"{MODEL_PREFIX}{entry.id}"


class _CopilotModelsPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    data: tuple[object, ...]


def _parse_chat_model_ids(payload: object) -> tuple[str, ...] | None:
    try:
        entries: Final = _CopilotModelsPayload.model_validate(payload).data
    except ValidationError:
        return None
    return tuple(dict.fromkeys(_valid_chat_model_ids(entries)))


def _lookup_timeout(error: APIConnectionError) -> httpx.TimeoutException | None:
    cause: Final = error.__cause__
    return cause if isinstance(cause, httpx.TimeoutException) else None


def _token_fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _str_param(params: Mapping[str, object], key: str) -> str | None:
    value: Final = params.get(key)
    return value if isinstance(value, str) and value else None


def _extra_headers_param(params: Mapping[str, object]) -> Mapping[str, str]:
    raw: Final = params.get("extra_headers")
    if not raw:
        return {}
    try:
        return _EXTRA_HEADERS.validate_python(raw)
    except ValidationError:
        return {}


@dataclass(frozen=True, slots=True)
class _Unauthenticated:
    reason: str


@dataclass(frozen=True, slots=True)
class _AppAuth:
    config: AppConfig


@dataclass(frozen=True, slots=True)
class _PerUserAuth:
    user_id: str
    credential_name: str
    github_token: str = field(repr=False)
    endpoints: GithubHostEndpoints


@dataclass(frozen=True, slots=True)
class _SharedAuth:
    token: str = field(repr=False)
    explicit_api_base: str | None
    host_key: str


_ListingAuth: TypeAlias = _Unauthenticated | _AppAuth | _PerUserAuth | _SharedAuth


def _listing_host(auth: _ListingAuth) -> str | None:
    match auth:
        case _Unauthenticated():
            return None
        case _AppAuth(config=config):
            return config.host
        case _PerUserAuth(endpoints=endpoints):
            return endpoints.host
        case _SharedAuth(host_key=host_key):
            return host_key


def _resolve_per_user_auth(credential_name: str) -> _PerUserAuth | _Unauthenticated:
    caller: Final = _LISTING_CALLER.get()
    if caller is None:
        return _Unauthenticated(f"per_user\x00\x00{credential_name}")
    connection: Final = caller.connections.get(credential_name)
    github_token: Final = connection.get("access_token") if connection is not None else None
    if connection is None or not isinstance(github_token, str) or not github_token:
        return _Unauthenticated(f"per_user\x00{caller.user_id}\x00{credential_name}")
    try:
        endpoints: Final = github_copilot_host_endpoints(credential_name)
    except BadRequestError:
        return _Unauthenticated(f"invalid_host\x00{credential_name}")
    if normalized_github_host(connection.get("github_host")) != endpoints.host:
        return _Unauthenticated(f"host_mismatch\x00{caller.user_id}\x00{credential_name}\x00{endpoints.host}")
    return _PerUserAuth(
        user_id=caller.user_id,
        credential_name=credential_name,
        github_token=github_token,
        endpoints=endpoints,
    )


class GithubCopilotModelInfo(BaseLLMModelInfo):
    def __init__(
        self,
        authenticator: Authenticator | None = None,
        client: HTTPHandler | None = None,
        app_token_manager: AppTokenManager | None = None,
    ) -> None:
        self._authenticator: Final = authenticator
        self._client: Final = client
        self._app_token_manager: Final = app_token_manager if app_token_manager is not None else APP_TOKEN_MANAGER

    def _get_authenticator(self) -> Authenticator:
        return self._authenticator if self._authenticator is not None else Authenticator()

    def _http_client(self, ssl_verify: bool | str | None) -> HTTPHandler:
        if self._client is not None:
            return self._client
        if ssl_verify is not None:
            return get_httpx_client(params={"ssl_verify": ssl_verify})
        return litellm.module_level_client

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseLLMModelInfo.validate_environment returns a dict
        resolved_key: Final = api_key if api_key is not None else self._get_authenticator().stored_access_token()
        if resolved_key is None:
            return {**headers}
        return {**get_copilot_default_headers(resolved_key), **headers}

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        return api_base or os.getenv("GITHUB_COPILOT_API_BASE") or DEFAULT_GITHUB_COPILOT_API_BASE

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key

    @staticmethod
    def get_base_model(model: str) -> str:
        return model.removeprefix(MODEL_PREFIX)

    def get_models(
        self, api_key: str | None = None, api_base: str | None = None
    ) -> list[str]:  # mutable-ok: BaseLLMModelInfo.get_models returns a list
        params: Final = MappingProxyType(
            {key: value for key, value in (("api_key", api_key), ("api_base", api_base)) if value is not None}
        )
        return self.discover_models(litellm_params=params or None)

    def _resolve_listing_auth(self, params: Mapping[str, object]) -> _ListingAuth:
        credential_name: Final = _str_param(params, "litellm_credential_name")
        if credential_name is not None and CredentialAccessor.find_credential(credential_name) is None:
            return _Unauthenticated(f"missing_credential\x00{credential_name}")

        try:
            configured_app: Final = app_config(params)
        except BadRequestError:
            return _Unauthenticated(f"invalid_app\x00{credential_name or ''}")
        if configured_app is not None:
            return _AppAuth(configured_app)

        try:
            per_user_credential: Final = github_copilot_per_user_credential_name(params)
        except BadRequestError:
            return _Unauthenticated(f"invalid_per_user\x00{credential_name or ''}")
        if per_user_credential is not None:
            return _resolve_per_user_auth(per_user_credential)

        explicit_api_base: Final = _str_param(params, "api_base")
        token: Final = self._get_authenticator().stored_access_token()
        if token is None:
            return _Unauthenticated("shared")
        host_key: Final = (
            explicit_api_base or os.getenv("GITHUB_COPILOT_API_BASE") or shared_login_github_host()
        ).rstrip("/")
        return _SharedAuth(token=token, explicit_api_base=explicit_api_base, host_key=host_key)

    def discovery_cache_key_suffix(self, *, litellm_params: Mapping[str, object] | None = None) -> str:
        auth: Final = self._resolve_listing_auth(litellm_params if litellm_params is not None else {})
        match auth:
            case _Unauthenticated(reason=reason):
                return f"unauthenticated\x00{reason}"
            case _AppAuth(config=config):
                return (
                    f"app\x00{config.app_id}\x00{config.installation_id}\x00"
                    f"{config.credential_name or ''}\x00{config.host}"
                )
            case _PerUserAuth(
                user_id=user_id,
                credential_name=credential_name,
                github_token=github_token,
                endpoints=endpoints,
            ):
                return (
                    f"per_user\x00{user_id}\x00{credential_name}\x00"
                    f"{endpoints.host}\x00{_token_fingerprint(github_token)}"
                )
            case _SharedAuth(token=token, host_key=host_key):
                return f"shared\x00{host_key}\x00{_token_fingerprint(token)}"

    def discover_models(
        self, litellm_params: Mapping[str, object] | None = None
    ) -> list[str]:  # mutable-ok: BaseLLMModelInfo.discover_models returns a list
        params: Final[Mapping[str, object]] = litellm_params if litellm_params is not None else {}
        raw_ssl: Final = params.get("ssl_verify")
        ssl_verify: Final = raw_ssl if isinstance(raw_ssl, (bool, str)) else None
        extra_headers: Final = _extra_headers_param(params)
        auth: Final = self._resolve_listing_auth(params)
        host: Final = _listing_host(auth)
        if host is not None and _TIMED_OUT_HOSTS.get_cache(host) is not None:
            raise httpx.ConnectTimeout(
                f"GitHub Copilot at {host} timed out in the last {GITHUB_TIMEOUT_COOLDOWN_SECONDS} seconds"
            )
        try:
            return self._discover(auth, extra_headers=extra_headers, ssl_verify=ssl_verify)
        except httpx.TimeoutException:
            if host is not None:
                _ = _TIMED_OUT_HOSTS.set_cache(host, True)
            raise

    def _discover(
        self, auth: _ListingAuth, *, extra_headers: Mapping[str, str], ssl_verify: bool | str | None
    ) -> list[str]:  # mutable-ok: BaseLLMModelInfo.discover_models returns a list
        match auth:
            case _Unauthenticated():
                return []
            case _AppAuth(config=config):
                try:
                    app_session: Final = self._app_token_manager.resolve(config)
                except (DeploymentCredentialAuthenticationError, BadRequestError) as e:
                    verbose_logger.warning(
                        "GitHub Copilot App model listing rejected credentials (%s)", type(e).__name__
                    )
                    return []
                return self._fetch_models(
                    api_base=app_session.api_base,
                    token=app_session.token,
                    integration_id=app_session.integration_id,
                    extra_headers=extra_headers,
                    ssl_verify=ssl_verify,
                )
            case _PerUserAuth(
                user_id=user_id,
                credential_name=credential_name,
                github_token=github_token,
                endpoints=endpoints,
            ):
                try:
                    user_session: Final = resolve_copilot_user_session(
                        user_id=user_id,
                        github_token=github_token,
                        credential_name=credential_name,
                        endpoints=endpoints,
                        timeout=LIST_MODELS_TIMEOUT_SECONDS,
                    )
                except CallerCredentialAuthenticationError as e:
                    verbose_logger.warning(
                        "GitHub Copilot user model listing rejected credentials (%s)", type(e).__name__
                    )
                    return []
                except APIConnectionError as e:
                    lookup_timeout: Final = _lookup_timeout(e)
                    if lookup_timeout is None:
                        raise
                    raise lookup_timeout from None
                return self._fetch_models(
                    api_base=user_session.api_base,
                    token=user_session.token,
                    integration_id=user_session.integration_id,
                    extra_headers=extra_headers,
                    ssl_verify=ssl_verify,
                    on_auth_rejected=lambda: evict_copilot_user_session(user_id, credential_name, endpoints.host),
                )
            case _SharedAuth(token=token, explicit_api_base=explicit_api_base):
                resolved_base: Final = (
                    explicit_api_base
                    or self._get_authenticator().get_api_base(timeout=LIST_MODELS_TIMEOUT_SECONDS)
                    or os.getenv("GITHUB_COPILOT_API_BASE")
                    or DEFAULT_GITHUB_COPILOT_API_BASE
                ).rstrip("/")
                return self._fetch_models(
                    api_base=resolved_base,
                    token=token,
                    integration_id=None,
                    extra_headers=extra_headers,
                    ssl_verify=ssl_verify,
                )

    def _fetch_models(
        self,
        *,
        api_base: str,
        token: str,
        integration_id: str | None,
        extra_headers: Mapping[str, str],
        ssl_verify: bool | str | None,
        on_auth_rejected: Callable[[], None] | None = None,
    ) -> list[str]:  # mutable-ok: BaseLLMModelInfo.discover_models returns a list
        headers: Final = with_caller_headers(get_copilot_default_headers(token), extra_headers)
        pin_session_authorization(headers, token, integration_id)
        response: Final = self._http_client(ssl_verify).get(
            url=f"{api_base.rstrip('/')}/models",
            headers=headers,
            timeout=LIST_MODELS_TIMEOUT_SECONDS,
        )
        if response.status_code in _AUTH_REJECTED_STATUSES:
            verbose_logger.warning("GitHub Copilot /models rejected credentials (status=%s)", response.status_code)
            if on_auth_rejected is not None:
                on_auth_rejected()
            return []
        if not response.is_success:
            raise RuntimeError(f"GitHub Copilot /models returned HTTP {response.status_code}")
        try:
            model_ids: Final = _parse_chat_model_ids(response.json())
        except ValueError as e:
            raise RuntimeError(f"GitHub Copilot /models returned invalid payload ({type(e).__name__})") from e
        if model_ids is None:
            raise RuntimeError("GitHub Copilot /models returned invalid payload (no data list)")
        return list(model_ids)
