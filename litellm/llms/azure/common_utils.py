import asyncio
import hashlib
import itertools
import json
import os
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import closing
from types import MappingProxyType
from typing import Final, Literal, NamedTuple, NoReturn, TypeVar, cast, overload
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import httpx
from aiohttp import ClientSession
from openai import DEFAULT_TIMEOUT, APIError, AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI
from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache
from litellm.constants import DEFAULT_MAX_RETRIES
from litellm.litellm_core_utils.core_helpers import SupportsGet, as_str_mapping, str_param
from litellm.litellm_core_utils.single_flight import SingleFlight, single_flight_lru_cache
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.http_handler import HTTPHandler, MaskedHTTPStatusError, normalize_keepalive_timeout
from litellm.llms.openai.common_utils import BaseOpenAILLM, OpenAIAsyncHTTPClient, OpenAIHTTPClient
from litellm.secret_managers.get_azure_ad_token_provider import (
    get_azure_ad_token_provider,
    single_flight_bearer_token_provider,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.secret_managers.get_azure_ad_token_provider import AzureCredentialType
from litellm.utils import add_path_to_api_base

azure_ad_cache: Final = DualCache()
_LAST_OPENAI_PATH_SEGMENT: Final = re.compile(r"^(.*/openai)(?=/|$)")
_FOUNDRY_PROJECT_V1_BASE_PATH: Final = re.compile(r"/api/projects/[^/]+/openai/v1/?$")


class _AzureAdTokenJson(TypedDict, total=False):
    access_token: ReadOnly[str]
    expires_in: ReadOnly[int]


class _AzureV1ClientParams(TypedDict, total=False, extra_items=object):
    base_url: ReadOnly[str]


@with_config(ConfigDict(extra="allow"))
class _AsyncAzureClientParams(TypedDict, total=False, extra_items=object):
    api_key: ReadOnly[str | None]
    azure_ad_token: ReadOnly[str | None]
    azure_ad_token_provider: ReadOnly[Callable[[], str | Awaitable[str]] | None]


_ASYNC_AZURE_CLIENT_PARAMS_ADAPTER: Final = TypeAdapter(_AsyncAzureClientParams)
_AZURE_AD_TOKEN_PROVIDER_ADAPTER: Final = TypeAdapter[Callable[[], str | Awaitable[str]] | None](
    Callable[[], str | Awaitable[str]] | None
)


def _callable_azure_ad_token_provider(provider: object) -> Callable[[], str | Awaitable[str]] | None:
    return _AZURE_AD_TOKEN_PROVIDER_ADAPTER.validate_python(provider) if callable(provider) else None


class _AzureGatewayClientParams(TypedDict, total=False, extra_items=object):
    api_version: ReadOnly[str]
    base_url: ReadOnly[str]
    max_retries: ReadOnly[int]
    timeout: ReadOnly[float | httpx.Timeout]


class AzureOpenAIError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
        headers: httpx.Headers | dict | None = None,
        body: dict | None = None,
    ):
        super().__init__(
            status_code=status_code,
            message=message,
            request=request,
            response=response,
            headers=headers,
            body=body,
        )


class EntraRejectionError(AzureOpenAIError):
    pass


_GUID: Final = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
_AADSTS_REASON: Final = re.compile(r"\bAADSTS(\d+)\b.*?(?:\.(?=[\s'\"\\]|$)|$)", re.MULTILINE)
_ENTRA_CREDENTIAL_REJECTION_CODES: Final = frozenset(
    {
        50012,
        50013,
        50027,
        50034,
        50053,
        50055,
        50057,
        50059,
        50076,
        50079,
        50126,
        50128,
        53003,
        65001,
        70001,
        70002,
        70011,
        70021,
        70025,
        70052,
        90002,
        90094,
        500011,
        500014,
        700016,
        700023,
        700024,
        700025,
        700027,
        700211,
        700213,
        700223,
        700238,
        7000112,
        7000215,
        7000218,
        7000222,
    }
)


def _entra_rejection_reason(message: str) -> str | None:
    reason: Final = _AADSTS_REASON.search(message)
    if reason is None or int(reason.group(1)) not in _ENTRA_CREDENTIAL_REJECTION_CODES:
        return None
    return _GUID.sub("<redacted>", reason.group(0))


def _entra_rejection(reason: str) -> EntraRejectionError:
    return EntraRejectionError(status_code=401, message=f"Failed to get Azure AD token: {reason}")


def entra_rejection_as_auth_error(error: Exception) -> EntraRejectionError | None:
    try:
        from azure.core.exceptions import ClientAuthenticationError
    except ImportError:
        return None
    if not isinstance(error, ClientAuthenticationError):
        return None
    status_code: Final = error.status_code
    if status_code is not None and (status_code == 429 or status_code >= 500):
        return None
    reason: Final = _entra_rejection_reason(str(error))
    return None if reason is None else _entra_rejection(reason)


def azure_ad_token_failure(error: Exception) -> Exception:
    """What `get_azure_ad_token` raises from a token provider's failure."""
    auth_error: Final = entra_rejection_as_auth_error(error)
    return auth_error if auth_error is not None else RuntimeError(f"Failed to get Azure AD token: {error}")


def _raise_entra_rejection_as_auth_error(error: Exception) -> NoReturn:
    auth_error: Final = entra_rejection_as_auth_error(error)
    if auth_error is None:
        raise error
    raise auth_error from error


def entra_token(provider: Callable[[], str]) -> str:
    try:
        return provider()
    except entra_rejection_types() as error:
        _raise_entra_rejection_as_auth_error(error)


def entra_rejection_types() -> tuple[type[Exception], ...]:
    try:
        from azure.core.exceptions import ClientAuthenticationError
    except ImportError:
        return ()
    return (ClientAuthenticationError,)


_EXCEPTION_CHAIN_MAX_DEPTH: Final = 16


def _exception_chain(error: BaseException) -> Iterator[BaseException]:
    link: BaseException | None = error  # rebind-ok: advances one link of the cause chain per iteration
    for _ in range(_EXCEPTION_CHAIN_MAX_DEPTH):
        if link is None:
            return
        yield link
        link = link.__cause__ or link.__context__


_REQUEST_FAILURE_TYPES: Final = (APIError, httpx.HTTPError)


def _ends_the_failed_attempt(link: BaseException, failed_attempt: BaseException) -> bool:
    return not isinstance(link, EntraRejectionError) and (
        isinstance(link, _REQUEST_FAILURE_TYPES) or type(link) is type(failed_attempt)
    )


def _links_within_the_failed_attempt(error: BaseException) -> Iterator[BaseException]:
    yield error
    yield from itertools.takewhile(
        lambda link: not _ends_the_failed_attempt(link, error), itertools.islice(_exception_chain(error), 1, None)
    )


def entra_rejection_in(error: BaseException) -> EntraRejectionError | None:
    return next(
        (link for link in _links_within_the_failed_attempt(error) if isinstance(link, EntraRejectionError)), None
    )


def caused_by_entra_rejection(error: BaseException) -> bool:
    return entra_rejection_in(error) is not None


async def _awaited_token(token: Awaitable[str]) -> str:
    try:
        return await token
    except entra_rejection_types() as error:
        _raise_entra_rejection_as_auth_error(error)


def _entra_rejections_as_auth_errors(
    provider: Callable[[], str | Awaitable[str]],
) -> Callable[[], str | Awaitable[str]]:
    def call_provider() -> str | Awaitable[str]:
        try:
            token: Final = provider()
        except entra_rejection_types() as error:
            _raise_entra_rejection_as_auth_error(error)
        return token if isinstance(token, str) else _awaited_token(token)

    return call_provider


def process_azure_headers(headers: httpx.Headers | Mapping[str, str]) -> dict[str, str]:
    openai_headers: Final[dict[str, str]] = {}
    if "x-ratelimit-limit-requests" in headers:
        openai_headers["x-ratelimit-limit-requests"] = headers["x-ratelimit-limit-requests"]
    if "x-ratelimit-remaining-requests" in headers:
        openai_headers["x-ratelimit-remaining-requests"] = headers["x-ratelimit-remaining-requests"]
    if "x-ratelimit-limit-tokens" in headers:
        openai_headers["x-ratelimit-limit-tokens"] = headers["x-ratelimit-limit-tokens"]
    if "x-ratelimit-remaining-tokens" in headers:
        openai_headers["x-ratelimit-remaining-tokens"] = headers["x-ratelimit-remaining-tokens"]
    llm_response_headers: Final = {f"llm_provider-{k}": v for k, v in headers.items()}

    return {**llm_response_headers, **openai_headers}


@single_flight_lru_cache
def _cached_entra_id_token_provider(
    tenant_id: str,
    client_id: str,
    client_secret: str,
    scope: str,
) -> Callable[[], str]:
    """Build (once per credential set) a bearer token provider backed by a `ClientSecretCredential`.

    The credential caches the access token internally and only talks to Entra ID when it is close
    to expiry, so reusing the provider keeps one AAD round trip per token lifetime instead of one
    per request.
    """
    from azure.identity import ClientSecretCredential

    return single_flight_bearer_token_provider(ClientSecretCredential(tenant_id, client_id, client_secret), scope)


@single_flight_lru_cache
def _cached_username_password_token_provider(
    client_id: str,
    azure_username: str,
    azure_password: str,
    scope: str,
) -> Callable[[], str]:
    from azure.identity import UsernamePasswordCredential

    credential: Final = UsernamePasswordCredential(
        client_id=client_id,
        username=azure_username,
        password=azure_password,
    )
    return single_flight_bearer_token_provider(credential, scope)


@single_flight_lru_cache
def _cached_azure_ad_token_refresh_provider(scope: str) -> Callable[[], str]:
    return get_azure_ad_token_provider(azure_scope=scope)


@single_flight_lru_cache
def _cached_default_azure_credential_provider(scope: str) -> Callable[[], str]:
    return get_azure_ad_token_provider(azure_scope=scope, azure_credential=AzureCredentialType.DefaultAzureCredential)


def cached_azure_ad_token_refresh_provider(scope: str) -> Callable[[], str]:
    return _cached_azure_ad_token_refresh_provider(scope)


def _param_or_env_set(
    litellm_params: Mapping[str, object], environ: Mapping[str, str], param_key: str, env_var_key: str
) -> bool:
    param_value: Final = litellm_params.get(param_key)
    return bool(param_value if param_value is not None else environ.get(env_var_key))


def uses_azure_entra_id_auth(
    litellm_params: Mapping[str, object], environ: Mapping[str, str], token_refresh_enabled: bool
) -> bool:
    client_id_set: Final = _param_or_env_set(litellm_params, environ, "client_id", "AZURE_CLIENT_ID")
    return (
        litellm_params.get("azure_ad_token_provider") is not None
        or bool(litellm_params.get("azure_ad_token"))
        or (
            client_id_set
            and _param_or_env_set(litellm_params, environ, "tenant_id", "AZURE_TENANT_ID")
            and _param_or_env_set(litellm_params, environ, "client_secret", "AZURE_CLIENT_SECRET")
        )
        or (
            client_id_set
            and _param_or_env_set(litellm_params, environ, "azure_username", "AZURE_USERNAME")
            and _param_or_env_set(litellm_params, environ, "azure_password", "AZURE_PASSWORD")
        )
        or token_refresh_enabled
    )


def has_explicit_azure_entra_credentials(params: SupportsGet | None) -> bool:
    return params is not None and (
        params.get("azure_ad_token_provider") is not None
        or bool(str_param(params, "azure_ad_token"))
        or all(str_param(params, field) for field in ("tenant_id", "client_id", "client_secret"))
    )


def resolve_azure_api_key(
    api_key: str | None,
    litellm_params: SupportsGet | None = None,
) -> str | None:
    if api_key:
        return api_key
    if has_explicit_azure_entra_credentials(litellm_params):
        return None
    return (
        litellm.api_key
        or litellm.azure_key
        or get_secret_str("AZURE_OPENAI_API_KEY")
        or get_secret_str("AZURE_API_KEY")
    )


def _async_azure_ad_token_provider(
    provider: Callable[[], str | Awaitable[str]],
) -> Callable[[], Awaitable[str]]:
    async def async_provider() -> str:
        token: Final = await asyncio.to_thread(provider)
        return token if isinstance(token, str) else await token

    return async_provider


def get_azure_ad_token_from_entra_id(
    tenant_id: str,
    client_id: str,
    client_secret: str,
    scope: str = "https://cognitiveservices.azure.com/.default",
) -> Callable[[], str]:
    """
    Get Azure AD token provider from `client_id`, `client_secret`, and `tenant_id`

    Args:
        tenant_id: str
        client_id: str
        client_secret: str
        scope: str

    Returns:
        callable that returns a bearer token.
    """
    verbose_logger.debug("Getting Azure AD Token from Entra ID")

    if tenant_id.startswith("os.environ/"):
        _tenant_id = get_secret_str(tenant_id)
    else:
        _tenant_id = tenant_id

    if client_id.startswith("os.environ/"):
        _client_id = get_secret_str(client_id)
    else:
        _client_id = client_id

    if client_secret.startswith("os.environ/"):
        _client_secret = get_secret_str(client_secret)
    else:
        _client_secret = client_secret

    verbose_logger.debug(
        "tenant_id=%s, client_id=%s, client_secret=[set=%s]",
        _tenant_id,
        _client_id,
        _client_secret is not None,
    )
    if _tenant_id is None or _client_id is None or _client_secret is None:
        raise ValueError("tenant_id, client_id, and client_secret must be provided")

    token_provider: Final = _cached_entra_id_token_provider(
        tenant_id=_tenant_id,
        client_id=_client_id,
        client_secret=_client_secret,
        scope=scope,
    )

    verbose_logger.debug("token_provider %s", token_provider)

    return token_provider


def get_azure_ad_token_from_username_password(
    client_id: str,
    azure_username: str,
    azure_password: str,
    scope: str = "https://cognitiveservices.azure.com/.default",
) -> Callable[[], str]:
    """
    Get Azure AD token provider from `client_id`, `azure_username`, and `azure_password`

    Args:
        client_id: str
        azure_username: str
        azure_password: str
        scope: str

    Returns:
        callable that returns a bearer token.
    """
    verbose_logger.debug(
        "client_id=%s, azure_username=[set=%s], azure_password=[set=%s]",
        client_id,
        azure_username is not None,
        azure_password is not None,
    )
    token_provider: Final = _cached_username_password_token_provider(
        client_id=client_id,
        azure_username=azure_username,
        azure_password=azure_password,
        scope=scope,
    )

    verbose_logger.debug("token_provider %s", token_provider)

    return token_provider


@single_flight_lru_cache
def _oidc_token_exchange(cache_key: str) -> SingleFlight[str]:
    return SingleFlight()


def _cached_oidc_token(cache_key: str) -> str | None:
    cached: Final = azure_ad_cache.get_cache(cache_key)
    return cached if isinstance(cached, str) else None


def _oidc_exchange_rejection_reason(error: MaskedHTTPStatusError) -> str | None:
    if error.response.status_code not in (400, 401):
        return None
    return _entra_rejection_reason(error.text or error.response.text)


def _exchange_oidc_token(cache_key: str, token_url: str, client_id: str, scope: str, oidc_token: str) -> str:
    cached_access_token: Final = _cached_oidc_token(cache_key)
    if cached_access_token is not None:
        return cached_access_token

    with closing(HTTPHandler(timeout=litellm.request_timeout)) as client:
        try:
            req_token: Final = client.post(
                token_url,
                data={
                    "client_id": client_id,
                    "grant_type": "client_credentials",
                    "scope": scope,
                    "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                    "client_assertion": oidc_token,
                },
            )
        except MaskedHTTPStatusError as error:
            reason: Final = _oidc_exchange_rejection_reason(error)
            if reason is None:
                raise
            raise _entra_rejection(reason) from error

    if req_token.status_code != 200:
        raise AzureOpenAIError(
            status_code=req_token.status_code,
            message=req_token.text,
        )

    azure_ad_token_json: Final[_AzureAdTokenJson] = req_token.json()
    azure_ad_token_access_token: Final = azure_ad_token_json.get("access_token", None)
    azure_ad_token_expires_in: Final = azure_ad_token_json.get("expires_in", None)

    if azure_ad_token_access_token is None:
        raise AzureOpenAIError(status_code=422, message="Azure AD Token access_token not returned")

    if azure_ad_token_expires_in is None:
        raise AzureOpenAIError(status_code=422, message="Azure AD Token expires_in not returned")

    azure_ad_cache.set_cache(
        key=cache_key,
        value=azure_ad_token_access_token,
        ttl=azure_ad_token_expires_in,
    )

    return azure_ad_token_access_token


def get_azure_ad_token_from_oidc(
    azure_ad_token: str,
    azure_client_id: str | None = None,
    azure_tenant_id: str | None = None,
    scope: str | None = None,
) -> str:
    """
    Get Azure AD token from OIDC token

    Args:
        azure_ad_token: str
        azure_client_id: Optional[str]
        azure_tenant_id: Optional[str]
        scope: str

    Returns:
        `azure_ad_token_access_token` - str
    """
    if scope is None:
        scope = "https://cognitiveservices.azure.com/.default"
    azure_authority_host: Final = os.getenv("AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com")
    azure_client_id = azure_client_id or os.getenv("AZURE_CLIENT_ID")
    azure_tenant_id = azure_tenant_id or os.getenv("AZURE_TENANT_ID")
    if azure_client_id is None or azure_tenant_id is None:
        raise AzureOpenAIError(
            status_code=422,
            message="AZURE_CLIENT_ID and AZURE_TENANT_ID must be set",
        )

    oidc_token: Final = get_secret_str(azure_ad_token)

    if oidc_token is None:
        raise AzureOpenAIError(
            status_code=401,
            message="OIDC token could not be retrieved from secret manager.",
        )

    azure_ad_token_cache_key: Final = json.dumps(
        {
            "azure_client_id": azure_client_id,
            "azure_tenant_id": azure_tenant_id,
            "azure_authority_host": azure_authority_host,
            "scope": scope,
            "oidc_token": oidc_token,
        }
    )

    cached_access_token: Final = _cached_oidc_token(azure_ad_token_cache_key)
    if cached_access_token is not None:
        return cached_access_token

    return _oidc_token_exchange(azure_ad_token_cache_key).run(
        lambda: _exchange_oidc_token(
            azure_ad_token_cache_key,
            token_url=f"{azure_authority_host}/{azure_tenant_id}/oauth2/v2.0/token",
            client_id=azure_client_id,
            scope=scope,
            oidc_token=oidc_token,
        )
    )


AZURE_V1_API_VERSION: Final = "v1"


def is_azure_openai_v1_base(api_base: str | None) -> bool:
    return api_base is not None and httpx.URL(api_base).path.rstrip("/").endswith("/openai/v1")


def default_azure_api_version(api_base: str | None, env_api_version: str | None) -> str:
    if is_azure_openai_v1_base(api_base):
        return AZURE_V1_API_VERSION
    return env_api_version or _azure_deployment_api_version(api_base) or litellm.AZURE_DEFAULT_API_VERSION


class _ParsedAzureDeploymentEndpoint(NamedTuple):
    base_url: str
    api_version: str | None
    extra_query: tuple[tuple[str, str], ...]


_AZURE_DEPLOYMENT_OPERATION_SUFFIXES: Final[tuple[str, ...]] = (
    "/chat/completions",
    "/completions",
    "/embeddings",
    "/audio/speech",
    "/audio/transcriptions",
    "/images/generations",
)


def _deployment_base_path(trimmed_path: str, suffix: str) -> str | None:
    if not trimmed_path.endswith(suffix):
        return None
    candidate: Final = trimmed_path.removesuffix(suffix).rstrip("/")
    _, deployments_sep, deployment = candidate.rpartition("/openai/deployments/")
    return candidate if deployments_sep and deployment and "/" not in deployment else None


def _parse_azure_deployment_endpoint(url: str) -> _ParsedAzureDeploymentEndpoint:
    parsed: Final = urlsplit(url)
    trimmed_path: Final = parsed.path.rstrip("/")
    stripped_path: Final = next(
        (
            matched_path
            for suffix in _AZURE_DEPLOYMENT_OPERATION_SUFFIXES
            if (matched_path := _deployment_base_path(trimmed_path, suffix)) is not None
        ),
        None,
    )
    base_path: Final = trimmed_path if stripped_path is None else stripped_path
    query_items: Final = parse_qsl(parsed.query, keep_blank_values=True)
    api_version: Final = next((value for key, value in query_items if key == "api-version" and value), None)
    extra_query: Final = tuple((key, value) for key, value in query_items if key != "api-version")
    return _ParsedAzureDeploymentEndpoint(
        base_url=urlunsplit((parsed.scheme, parsed.netloc, base_path, "", "")),
        api_version=api_version,
        extra_query=extra_query,
    )


def _azure_deployment_api_version(api_base: str | None) -> str | None:
    if api_base is None or "/openai/deployments" not in api_base:
        return None
    api_version: Final = _parse_azure_deployment_endpoint(api_base).api_version
    return None if BaseAzureLLM.is_azure_v1_api_version(api_version) else api_version


def _azure_deployment_client_updates(
    azure_endpoint: str, existing_params: Mapping[str, object]
) -> Mapping[str, object]:
    endpoint: Final = _parse_azure_deployment_endpoint(azure_endpoint)
    api_version_update: Final = (
        (("api_version", endpoint.api_version),)
        if endpoint.api_version is not None and not existing_params.get("api_version")
        else ()
    )
    existing_query: Final = as_str_mapping(existing_params.get("default_query"))
    default_query_update: Final = (
        (
            (
                "default_query",
                {**dict(endpoint.extra_query), **existing_query}
                if existing_query is not None
                else dict(endpoint.extra_query),
            ),
        )
        if endpoint.extra_query
        else ()
    )
    return MappingProxyType(dict((("base_url", endpoint.base_url), *api_version_update, *default_query_update)))


def select_azure_base_url_or_endpoint(azure_client_params: dict):
    params: Final = as_str_mapping(azure_client_params)  # pyright: ignore[reportUnknownArgumentType]  # untyped dict
    azure_endpoint: Final = params.get("azure_endpoint") if params is not None else None
    if params is not None and isinstance(azure_endpoint, str) and "/openai/deployments" in azure_endpoint:
        azure_client_params.update(_azure_deployment_client_updates(azure_endpoint, params))
        azure_client_params.pop("azure_endpoint")

    return azure_client_params


def get_azure_ad_token(
    litellm_params: GenericLiteLLMParams,
) -> str | None:
    """
    Get Azure AD token from various authentication methods.

    This function tries different methods to obtain an Azure AD token:
    1. From an existing token provider
    2. From Entra ID using tenant_id, client_id, and client_secret
    3. From username and password
    4. From OIDC token
    5. From a service principal with secret workflow
    6. From DefaultAzureCredential

    Args:
        litellm_params: Dictionary containing authentication parameters
            - azure_ad_token_provider: Optional callable that returns a token
            - azure_ad_token: Optional existing token
            - tenant_id: Optional Azure tenant ID
            - client_id: Optional Azure client ID
            - client_secret: Optional Azure client secret
            - azure_username: Optional Azure username
            - azure_password: Optional Azure password

    Returns:
        Azure AD token as string if successful, None otherwise
    """
    # Extract parameters
    # Use `or` instead of default parameter to handle cases where key exists but value is None
    azure_ad_token_provider = litellm_params.get("azure_ad_token_provider")
    azure_ad_token = str_param(litellm_params, "azure_ad_token") or get_secret_str("AZURE_AD_TOKEN")
    tenant_id: Final = str_param(litellm_params, "tenant_id") or os.getenv("AZURE_TENANT_ID")
    client_id: Final = str_param(litellm_params, "client_id") or os.getenv("AZURE_CLIENT_ID")
    client_secret: Final = str_param(litellm_params, "client_secret") or os.getenv("AZURE_CLIENT_SECRET")
    azure_username: Final = str_param(litellm_params, "azure_username") or os.getenv("AZURE_USERNAME")
    azure_password: Final = str_param(litellm_params, "azure_password") or os.getenv("AZURE_PASSWORD")
    scope = str_param(litellm_params, "azure_scope") or os.getenv(
        "AZURE_SCOPE", "https://cognitiveservices.azure.com/.default"
    )
    # Try to get token provider from Entra ID
    if azure_ad_token_provider is None and tenant_id and client_id and client_secret:
        verbose_logger.debug("Using Azure AD Token Provider from Entra ID for Azure Auth")
        azure_ad_token_provider = get_azure_ad_token_from_entra_id(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret,
            scope=scope,
        )

    # Try to get token provider from username and password
    if azure_ad_token_provider is None and azure_username and azure_password and client_id:
        verbose_logger.debug("Using Azure Username and Password for Azure Auth")
        azure_ad_token_provider = get_azure_ad_token_from_username_password(
            azure_username=azure_username,
            azure_password=azure_password,
            client_id=client_id,
            scope=scope,
        )

    # Try to get token from OIDC
    if client_id and tenant_id and azure_ad_token and azure_ad_token.startswith("oidc/"):
        verbose_logger.debug("Using Azure OIDC Token for Azure Auth")
        azure_ad_token = get_azure_ad_token_from_oidc(
            azure_ad_token=azure_ad_token,
            azure_client_id=client_id,
            azure_tenant_id=tenant_id,
            scope=scope,
        )
    # Try to get token provider from service principal or DefaultAzureCredential
    elif azure_ad_token_provider is None and litellm.enable_azure_ad_token_refresh is True:
        verbose_logger.debug(
            "Using Azure AD token provider based on Service Principal with Secret workflow or DefaultAzureCredential for Azure Auth"
        )
        try:
            azure_ad_token_provider = _cached_azure_ad_token_refresh_provider(scope)
        except ValueError:
            verbose_logger.debug("Azure AD Token Provider could not be used.")
        except Exception as e:
            verbose_logger.error(
                "Error calling Azure AD token provider: %s. Follow docs - https://docs.litellm.ai/docs/providers/azure/#azure-ad-token-refresh---defaultazurecredential",
                e,
            )
            raise e

        #########################################################
        # If litellm.enable_azure_ad_token_refresh is True and no other token provider is available,
        # try to get DefaultAzureCredential provider
        #########################################################
        if azure_ad_token_provider is None and azure_ad_token is None:
            azure_ad_token_provider = BaseAzureLLM.try_get_default_azure_credential_provider(
                scope=scope,
            )

    # Execute the token provider to get the token if available
    if azure_ad_token_provider and callable(azure_ad_token_provider):
        try:
            token: Final = azure_ad_token_provider()
            if not isinstance(token, str):
                verbose_logger.error("Azure AD token provider returned non-string value: %s", type(token))
                raise TypeError(f"Azure AD token must be a string, got {type(token)}")
            else:
                azure_ad_token = token
        except TypeError:
            # Re-raise TypeError directly
            raise
        except Exception as e:
            verbose_logger.error("Error calling Azure AD token provider: %s", e)
            raise azure_ad_token_failure(e) from e

    return azure_ad_token


_AzureHeaders = TypeVar("_AzureHeaders", bound="dict[str, str] | dict[str, object]")
_AZURE_AUTH_HEADER_NAMES: Final = frozenset(("api-key", "authorization"))
_REDACTED_AZURE_HEADER_VALUE: Final = "***REDACTED***"


def _resolve_azure_ad_token(azure_client_params: Mapping[str, object]) -> str | None:
    azure_ad_token: Final = azure_client_params.get("azure_ad_token")
    if isinstance(azure_ad_token, str) and azure_ad_token:
        return azure_ad_token
    token_provider: Final = azure_client_params.get("azure_ad_token_provider")
    provided_token: Final = token_provider() if callable(token_provider) else None
    return provided_token if isinstance(provided_token, str) and provided_token else None


def get_azure_request_auth_headers(
    headers: Mapping[str, str],
    azure_client_params: Mapping[str, object],
) -> Mapping[str, str]:
    if any(name.lower() in _AZURE_AUTH_HEADER_NAMES for name in headers):
        return headers
    azure_ad_token: Final = _resolve_azure_ad_token(azure_client_params)
    if azure_ad_token is not None:
        return MappingProxyType({**headers, "Authorization": f"Bearer {azure_ad_token}"})
    api_key: Final = azure_client_params.get("api_key")
    if isinstance(api_key, str) and api_key:
        return MappingProxyType({**headers, "api-key": api_key})
    return headers


def redact_azure_auth_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    return {
        name: (_REDACTED_AZURE_HEADER_VALUE if name.lower() in _AZURE_AUTH_HEADER_NAMES else value)
        for name, value in headers.items()
    }


def _call_timeout(timeout: object) -> float | httpx.Timeout:
    match timeout:
        case httpx.Timeout() | float() | int():
            return timeout
        case str() if timeout.strip():
            return float(timeout)
        case _:
            return DEFAULT_TIMEOUT


def _requested_max_retries(max_retries: object) -> int | None:
    match max_retries:
        case int():
            return max_retries
        case float() if max_retries.is_integer():
            return int(max_retries)
        case str() if max_retries.strip():
            return int(max_retries)
        case _:
            return None


def _call_max_retries(max_retries: object) -> int:
    requested: Final = _requested_max_retries(max_retries)
    return requested if requested is not None and requested >= 0 else DEFAULT_MAX_RETRIES


def _with_call_options(
    client: AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI, timeout: float | httpx.Timeout, max_retries: int
) -> AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI:
    if client.timeout == timeout and client.max_retries == max_retries:
        return client
    return client.with_options(timeout=timeout, max_retries=max_retries)


class BaseAzureLLM(BaseOpenAILLM):
    @staticmethod
    def _try_get_default_azure_credential_provider(
        scope: str,
    ) -> Callable[[], str] | None:
        """
        Try to get DefaultAzureCredential provider

        Args:
            scope: Azure scope for the token

        Returns:
            Token provider callable if DefaultAzureCredential is enabled and available, None otherwise
        """
        verbose_logger.debug("Attempting to use DefaultAzureCredential for Azure Auth")

        try:
            azure_ad_token_provider: Final = _cached_default_azure_credential_provider(scope)
            verbose_logger.debug("Successfully obtained Azure AD token provider using DefaultAzureCredential")
            return azure_ad_token_provider
        except Exception as e:
            verbose_logger.debug("DefaultAzureCredential failed: %s", e)
            return None

    @classmethod
    def try_get_default_azure_credential_provider(
        cls,
        scope: str,
    ) -> Callable[[], str] | None:
        return cls._try_get_default_azure_credential_provider(scope)

    def get_azure_openai_client(
        self,
        api_key: str | None,
        api_base: str | None,
        api_version: str | None = None,
        client: AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI | None = None,
        litellm_params: dict[str, object] | None = None,
        _is_async: bool = False,
        model: str | None = None,
    ) -> AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI | None:
        openai_client: AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI | None = None
        client_initialization_params: Final[dict[str, object]] = locals()
        client_initialization_params["is_async"] = _is_async
        _lp: Final = litellm_params or {}
        _ad_provider: Final = _lp.get("azure_ad_token_provider")
        _ad_token: Final = _lp.get("azure_ad_token")
        _client_secret: Final = _lp.get("client_secret")
        _azure_password: Final = _lp.get("azure_password")
        client_initialization_params["azure_ad_token"] = (
            hashlib.sha256(_ad_token.encode()).hexdigest() if isinstance(_ad_token, str) else None
        )
        client_initialization_params["azure_ad_token_provider"] = (
            f"provider_id={id(_ad_provider) if callable(_ad_provider) else None}"
            f"|tenant_id={_lp.get('tenant_id')}"
            f"|client_id={_lp.get('client_id')}"
            f"|client_secret={hashlib.sha256(_client_secret.encode()).hexdigest() if isinstance(_client_secret, str) else None}"
            f"|azure_username={_lp.get('azure_username')}"
            f"|azure_password={hashlib.sha256(_azure_password.encode()).hexdigest() if isinstance(_azure_password, str) else None}"
            f"|azure_scope={_lp.get('azure_scope')}"
        )
        client_initialization_params["keepalive_timeout"] = normalize_keepalive_timeout(_lp.get("keepalive_timeout"))
        if client is not None:
            if (
                api_version is not None
                and isinstance(client, (AzureOpenAI, AsyncAzureOpenAI))
                and isinstance(client._custom_query, dict)  # pyright: ignore[reportPrivateUsage]  # SDK query internals
            ):
                # set api_version to version passed by user
                client._custom_query.setdefault(  # pyright: ignore[reportPrivateUsage]  # SDK query internals
                    "api-version", api_version
                )
            return client

        call_timeout: Final = _call_timeout(_lp.get("timeout"))
        call_max_retries: Final = _call_max_retries(_lp.get("max_retries"))
        cached_client: Final = self.get_cached_openai_client(
            client_initialization_params=client_initialization_params,
            client_type="azure",
        )
        if cached_client:
            if isinstance(cached_client, (AzureOpenAI, AsyncAzureOpenAI, OpenAI, AsyncOpenAI)):
                return _with_call_options(cached_client, call_timeout, call_max_retries)

        azure_client_params: Final = self.initialize_azure_sdk_client(
            litellm_params={**_lp, "timeout": call_timeout, "max_retries": call_max_retries},
            api_key=api_key,
            api_base=api_base,
            model_name=model,
            api_version=api_version,
            is_async=_is_async,
        )

        # For Azure v1 API, use standard OpenAI client instead of AzureOpenAI
        # See: https://learn.microsoft.com/en-us/azure/ai-services/openai/reference#api-specs
        if self.is_azure_v1_api_version(api_version):
            # Extract only params that OpenAI client accepts
            # Always use /openai/v1/ regardless of whether user passed "v1", "latest", or "preview"
            # The OpenAI client accepts a callable for `api_key` and re-invokes it
            # on every request (via `_refresh_api_key`), so passing
            # `azure_ad_token_provider` directly preserves Azure AD token refresh
            # behavior that the regular AzureOpenAI client provides.
            v1_client_params: Final[_AsyncAzureClientParams] = _ASYNC_AZURE_CLIENT_PARAMS_ADAPTER.validate_python(
                azure_client_params
            )
            v1_token_provider: Final = (
                v1_client_params.get("api_key")
                or v1_client_params.get("azure_ad_token_provider")
                or v1_client_params.get("azure_ad_token")
            )
            v1_api_key: Final[str | Callable[[], str | Awaitable[str]] | None] = (
                _async_azure_ad_token_provider(v1_token_provider)
                if _is_async is True and callable(v1_token_provider)
                else v1_token_provider
            )

            v1_base: Final = httpx.URL(api_base or "")
            v1_query: Final = v1_base.params.remove("api-version")
            v1_trimmed: Final = str(v1_base.copy_with(query=None)).rstrip("/")
            v1_root: Final = (
                v1_trimmed if v1_trimmed.endswith("/openai/v1") else f"{v1_trimmed.removesuffix('/openai')}/openai/v1"
            )
            v1_params: Final[_AzureV1ClientParams] = {
                "api_key": v1_api_key or "",
                "base_url": f"{v1_root}/",
                "default_query": dict(v1_query),
            }
            if "timeout" in azure_client_params:
                v1_params["timeout"] = azure_client_params["timeout"]
            if "max_retries" in azure_client_params:
                v1_params["max_retries"] = azure_client_params["max_retries"]
            if "http_client" in azure_client_params:
                v1_params["http_client"] = azure_client_params["http_client"]

            verbose_logger.debug("Using Azure v1 API with base_url: %s", v1_params["base_url"])

            if _is_async is True:
                openai_client = AsyncOpenAI(**v1_params)
            else:
                openai_client = OpenAI(**v1_params)
        else:
            # Traditional Azure API uses AzureOpenAI client
            if _is_async is True:
                async_azure_client_params: Final[_AsyncAzureClientParams] = (
                    _ASYNC_AZURE_CLIENT_PARAMS_ADAPTER.validate_python(azure_client_params)
                )
                async_token_provider_candidate: Final = async_azure_client_params.get("azure_ad_token_provider")
                async_azure_client_params_with_threaded_provider: Final[_AsyncAzureClientParams] = (
                    {
                        **async_azure_client_params,
                        "azure_ad_token_provider": _async_azure_ad_token_provider(async_token_provider_candidate),
                    }
                    if async_token_provider_candidate is not None
                    else async_azure_client_params
                )
                openai_client = AsyncAzureOpenAI(**async_azure_client_params_with_threaded_provider)
            else:
                openai_client = AzureOpenAI(**azure_client_params)

        # save client in-memory cache
        self.set_cached_openai_client(
            openai_client=openai_client,
            client_initialization_params=client_initialization_params,
            client_type="azure",
            litellm_owned_client=self.owns_wrapped_http_client(azure_client_params.get("http_client")),
        )
        return openai_client

    def initialize_azure_sdk_client(
        self,
        litellm_params: dict,
        api_key: str | None,
        api_base: str | None,
        model_name: str | None,
        api_version: str | None,
        is_async: bool,
    ) -> dict:
        azure_ad_token_provider = _callable_azure_ad_token_provider(litellm_params.get("azure_ad_token_provider"))
        # If we have api_key, then we have higher priority
        azure_ad_token = litellm_params.get("azure_ad_token")

        # litellm_params sometimes contains the key, but the value is None
        # We should respect environment variables in this case
        tenant_id: Final = self._resolve_env_var(litellm_params, "tenant_id", "AZURE_TENANT_ID")
        client_id: Final = self._resolve_env_var(litellm_params, "client_id", "AZURE_CLIENT_ID")
        client_secret: Final = self._resolve_env_var(litellm_params, "client_secret", "AZURE_CLIENT_SECRET")
        azure_username: Final = self._resolve_env_var(litellm_params, "azure_username", "AZURE_USERNAME")
        azure_password: Final = self._resolve_env_var(litellm_params, "azure_password", "AZURE_PASSWORD")
        scope = self._resolve_env_var(litellm_params, "azure_scope", "AZURE_SCOPE")
        if scope is None:
            scope = "https://cognitiveservices.azure.com/.default"

        max_retries: Final = _call_max_retries(litellm_params.get("max_retries"))
        timeout: Final = litellm_params.get("timeout")
        if not api_key and azure_ad_token_provider is None and tenant_id and client_id and client_secret:
            verbose_logger.debug("Using Azure AD Token Provider from Entra ID for Azure Auth")
            azure_ad_token_provider = get_azure_ad_token_from_entra_id(
                tenant_id=tenant_id,
                client_id=client_id,
                client_secret=client_secret,
                scope=scope,
            )
        if azure_ad_token_provider is None and azure_username and azure_password and client_id:
            verbose_logger.debug("Using Azure Username and Password for Azure Auth")
            azure_ad_token_provider = get_azure_ad_token_from_username_password(
                azure_username=azure_username,
                azure_password=azure_password,
                client_id=client_id,
                scope=scope,
            )

        if azure_ad_token is not None and azure_ad_token.startswith("oidc/"):
            verbose_logger.debug("Using Azure OIDC Token for Azure Auth")
            azure_ad_token = get_azure_ad_token_from_oidc(
                azure_ad_token=azure_ad_token,
                azure_client_id=client_id,
                azure_tenant_id=tenant_id,
                scope=scope,
            )
        elif not api_key and azure_ad_token_provider is None and litellm.enable_azure_ad_token_refresh is True:
            verbose_logger.debug(
                "Using Azure AD token provider based on Service Principal with Secret workflow for Azure Auth"
            )
            try:
                azure_ad_token_provider = _cached_azure_ad_token_refresh_provider(scope)
            except ValueError:
                verbose_logger.debug("Azure AD Token Provider could not be used.")
        if api_version is None:
            api_version = (
                os.getenv("AZURE_API_VERSION")
                or _azure_deployment_api_version(api_base)
                or litellm.AZURE_DEFAULT_API_VERSION
            )

        _api_key = api_key
        if _api_key is not None and isinstance(_api_key, str):
            # only show first 5 chars of api_key
            _api_key = _api_key[:8] + "*" * 15
        verbose_logger.debug(
            "Initializing Azure OpenAI Client for %s, Api Base: %s, Api Key:%s", model_name, api_base, _api_key
        )
        azure_client_params = {
            "api_key": api_key,
            "azure_endpoint": api_base,
            "api_version": api_version,
            "azure_ad_token": azure_ad_token,
            "azure_ad_token_provider": azure_ad_token_provider,
        }
        # init http client + SSL Verification settings
        if is_async is True:
            lp_map: Final = as_str_mapping(litellm_params)  # pyright: ignore[reportUnknownArgumentType]  # initialize_azure_openai_client takes untyped dict
            shared_session_val: Final[object] = lp_map.get("shared_session") if lp_map is not None else None
            keepalive_val: Final[object] = lp_map.get("keepalive_timeout") if lp_map is not None else None
            azure_client_params["http_client"] = self._get_async_http_client(
                shared_session=shared_session_val if isinstance(shared_session_val, ClientSession) else None,
                keepalive_timeout=normalize_keepalive_timeout(keepalive_val),
            )
        else:
            azure_client_params["http_client"] = self._get_sync_http_client()

        azure_client_params["max_retries"] = max_retries
        if timeout is not None:
            azure_client_params["timeout"] = timeout

        if azure_ad_token_provider is not None:
            azure_client_params["azure_ad_token_provider"] = _entra_rejections_as_auth_errors(azure_ad_token_provider)
        # this decides if we should set azure_endpoint or base_url on Azure OpenAI Client
        # required to support GPT-4 vision enhancements, since base_url needs to be set on Azure OpenAI Client

        azure_client_params = select_azure_base_url_or_endpoint(azure_client_params=azure_client_params)

        return azure_client_params

    def _init_azure_client_for_cloudflare_ai_gateway(
        self,
        api_base: str,
        model: str,
        api_version: str,
        max_retries: int,
        timeout: float | httpx.Timeout,
        litellm_params: dict,
        api_key: str | None,
        azure_ad_token: str | None,
        azure_ad_token_provider: Callable[[], str] | None,
        acompletion: bool,
        client: AzureOpenAI | AsyncAzureOpenAI | None = None,
    ) -> AzureOpenAI | AsyncAzureOpenAI:
        ## build base url - assume api base includes resource name
        tenant_id: Final = litellm_params.get("tenant_id", os.getenv("AZURE_TENANT_ID"))
        client_id: Final = litellm_params.get("client_id", os.getenv("AZURE_CLIENT_ID"))
        scope: Final = litellm_params.get(
            "azure_scope",
            os.getenv("AZURE_SCOPE", "https://cognitiveservices.azure.com/.default"),
        )
        if client is None:
            if not api_base.endswith("/"):
                api_base += "/"
            api_base += f"{model}"

            azure_client_params: Final[_AzureGatewayClientParams] = {
                "api_version": api_version,
                "base_url": f"{api_base}",
                "http_client": (
                    litellm.aclient_session or OpenAIAsyncHTTPClient()
                    if acompletion
                    else litellm.client_session or OpenAIHTTPClient()
                ),
                "max_retries": max_retries,
                "timeout": timeout,
            }
            if api_key is not None:
                azure_client_params["api_key"] = api_key
            elif azure_ad_token is not None:
                if azure_ad_token.startswith("oidc/"):
                    azure_ad_token = get_azure_ad_token_from_oidc(
                        azure_ad_token=azure_ad_token,
                        azure_client_id=client_id,
                        azure_tenant_id=tenant_id,
                        scope=scope,
                    )

                azure_client_params["azure_ad_token"] = azure_ad_token
            if azure_ad_token_provider is not None:
                azure_client_params["azure_ad_token_provider"] = azure_ad_token_provider

            if acompletion is True:
                client = AsyncAzureOpenAI(**azure_client_params)
            else:
                client = AzureOpenAI(**azure_client_params)
        return client

    @staticmethod
    def _base_validate_azure_environment(
        headers: _AzureHeaders, litellm_params: GenericLiteLLMParams | None, *, prefer_deployment_entra: bool = True
    ) -> _AzureHeaders:
        litellm_params = litellm_params or GenericLiteLLMParams()

        # Check if api-key is already in headers; if so, use it
        if "api-key" in headers:
            return headers

        api_key: Final = (
            resolve_azure_api_key(litellm_params.api_key, litellm_params)
            if prefer_deployment_entra
            else resolve_azure_api_key(litellm_params.api_key)
        )

        if api_key:
            headers["api-key"] = api_key
            return headers

        ### Fallback to Azure AD token-based authentication if no API key is available
        ### Retrieves Azure AD token and adds it to the Authorization header
        azure_ad_token: Final = get_azure_ad_token(litellm_params)
        if azure_ad_token:
            headers["Authorization"] = f"Bearer {azure_ad_token}"

        return headers

    @overload
    @classmethod
    def base_validate_azure_environment(
        cls,
        headers: dict[str, str],  # mutable-ok: mirrors override contract
        litellm_params: GenericLiteLLMParams | None,
        *,
        prefer_deployment_entra: bool = True,
    ) -> dict[str, str]: ...  # mutable-ok: mirrors override contract

    @overload
    @classmethod
    def base_validate_azure_environment(
        cls,
        headers: dict[str, object],  # mutable-ok: mirrors override contract
        litellm_params: GenericLiteLLMParams | None,
        *,
        prefer_deployment_entra: bool = True,
    ) -> dict[str, object]: ...  # mutable-ok: mirrors override contract

    @classmethod
    def base_validate_azure_environment(
        cls,
        headers: _AzureHeaders,
        litellm_params: GenericLiteLLMParams | None,
        *,
        prefer_deployment_entra: bool = True,
    ) -> _AzureHeaders:
        return cls._base_validate_azure_environment(
            headers, litellm_params, prefer_deployment_entra=prefer_deployment_entra
        )

    @staticmethod
    def resolve_azure_api_base(api_base: str | None) -> str | None:
        return api_base or litellm.api_base or get_secret_str("AZURE_API_BASE")

    @staticmethod
    def _get_base_azure_url(
        api_base: str | None,
        litellm_params: GenericLiteLLMParams | Mapping[str, object] | None,
        route: Literal["/openai/responses", "/openai/vector_stores"] | str,
        default_api_version: str | Literal["latest", "preview"] | None = None,
    ) -> str:
        """
        Get the base Azure URL for the given route and API version.

        Args:
            api_base: The base URL of the Azure API.
            litellm_params: The litellm parameters.
            route: The route to the API.
            default_api_version: The default API version to use if no api_version is provided. If 'latest', it will use `openai/v1/...` route.
        """

        api_base = BaseAzureLLM.resolve_azure_api_base(api_base)
        if api_base is None:
            raise ValueError(
                f"api_base is required for Azure AI Studio. Please set the api_base parameter. Passed `api_base={api_base}`"
            )
        original_url: Final = httpx.URL(api_base)

        # Extract api_version or use default
        litellm_params = litellm_params or {}
        api_version: Final = cast(str | None, litellm_params.get("api_version")) or default_api_version

        # Create a new dictionary with existing params
        query_params: Final = dict(original_url.params)

        # Add api_version if needed
        if "api-version" not in query_params and api_version:
            query_params["api-version"] = api_version

        # Add the path to the base URL
        if route not in api_base:
            new_url = add_path_to_api_base(api_base=api_base, ending_path=route)
        else:
            new_url = api_base

        if BaseAzureLLM.is_azure_v1_api_version(api_version):
            # ensure the request go to /openai/v1 and not just /openai
            if "/openai/v1" not in new_url:
                parsed_url: Final = httpx.URL(new_url)
                new_url = str(parsed_url.copy_with(path=_LAST_OPENAI_PATH_SEGMENT.sub(r"\1/v1", parsed_url.path, 1)))

        # Use the new query_params dictionary
        final_url: Final = httpx.URL(new_url).copy_with(params=query_params)

        return str(final_url)

    @classmethod
    def get_base_azure_url(
        cls,
        api_base: str | None,
        litellm_params: GenericLiteLLMParams | Mapping[str, object] | None,
        route: Literal["/openai/responses", "/openai/vector_stores"] | str,
        default_api_version: str | Literal["latest", "preview"] | None = None,
    ) -> str:
        return cls._get_base_azure_url(api_base, litellm_params, route, default_api_version)

    @staticmethod
    def get_azure_v1_image_url(api_base: str, api_version: str | None, route: str) -> str | None:
        """
        Azure's v1 surface serves images at ``/openai/v1/images/{generations,edits}`` and routes by
        ``model`` in the request body, so any deployment path and stale ``api-version`` in
        ``api_base`` have to be dropped.

        Returns None when ``api_version`` is a dated one, which still uses the deployment route.
        """
        if not BaseAzureLLM.is_azure_v1_api_version(api_version):
            return None

        base_url: Final = httpx.URL(api_base)
        openai_path_start: Final = base_url.path.find("/openai")
        resource_base: Final = str(
            base_url.copy_with(
                path=base_url.path if openai_path_start == -1 else base_url.path[:openai_path_start],
                params=httpx.QueryParams(tuple((k, v) for k, v in base_url.params.multi_items() if k != "api-version")),
            )
        )
        return BaseAzureLLM._get_base_azure_url(
            api_base=resource_base,
            litellm_params=MappingProxyType({"api_version": api_version}),
            route=route,
        )

    @staticmethod
    def is_azure_v1_api_version(api_version: str | None) -> bool:
        if api_version is None:
            return False
        return api_version in {"preview", "latest", "v1"}

    @staticmethod
    def is_foundry_project_v1_base(api_base: str | None) -> bool:
        return api_base is not None and _FOUNDRY_PROJECT_V1_BASE_PATH.search(httpx.URL(api_base).path) is not None

    @staticmethod
    def is_api_version_opt_out(api_version: str | None) -> bool:
        return api_version is not None and api_version.lower() == "none"

    @classmethod
    def opt_out_client_api_version(cls, api_version: str | None) -> str | None:
        return "v1" if cls.is_api_version_opt_out(api_version) else api_version

    @classmethod
    def client_api_version(cls, api_base: str | None, api_version: str | None) -> str | None:
        if cls.is_foundry_project_v1_base(api_base):
            return AZURE_V1_API_VERSION
        return cls.opt_out_client_api_version(api_version)

    def _resolve_env_var(
        self, litellm_params: Mapping[str, str | None], param_key: str, env_var_key: str
    ) -> str | None:
        """Resolve the environment variable for a given parameter key.

        The logic here is different from `params.get(key, os.getenv(env_var))` because
        litellm_params may contain the key with a None value, in which case we want
        to fallback to the environment variable.
        """
        param_value: Final = litellm_params.get(param_key)
        if param_value is not None:
            return param_value
        return os.getenv(env_var_key)


class AzureCredentials(NamedTuple):
    api_base: str | None
    api_key: str | None
    api_version: str | None


def get_azure_credentials(
    api_base: str | None = None,
    api_key: str | None = None,
    api_version: str | None = None,
    litellm_params: SupportsGet | None = None,
) -> AzureCredentials:
    """Resolve Azure credentials from params, litellm globals, and env vars."""
    resolved_api_base: Final = api_base or litellm.api_base or get_secret_str("AZURE_API_BASE")
    resolved_api_version: Final = (
        api_version
        or litellm.api_version
        or default_azure_api_version(resolved_api_base, get_secret_str("AZURE_API_VERSION"))
    )
    resolved_api_key: Final = resolve_azure_api_key(api_key=api_key, litellm_params=litellm_params)
    return AzureCredentials(
        api_base=resolved_api_base,
        api_key=resolved_api_key,
        api_version=resolved_api_version,
    )
