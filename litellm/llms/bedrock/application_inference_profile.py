import asyncio
import contextlib
import functools
import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import ClassVar, Final, Protocol, TypeAlias
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.get_litellm_params import AWS_CREDENTIAL_KWARGS_KEYS
from litellm.llms.bedrock.base_aws_llm import AwsAuthError, BaseAWSLLM, bedrock_bearer_token
from litellm.llms.bedrock.common_utils import (
    BedrockModelInfo,
    bedrock_control_plane_base_url,
    configured_bedrock_control_plane_endpoint,
    strip_bedrock_routing_prefix,
)
from litellm.llms.bedrock.session_identity import resolve_bedrock_session_identity
from litellm.llms.bedrock.web_identity_session_policy import (
    BEDROCK_INFERENCE_PROFILE_LOOKUP_SESSION_POLICY,
    WebIdentitySessionPolicy,
)
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.llms.bedrock import AwsAuthParams, AwsSessionTag

PROFILE_LOOKUP_TIMEOUT: Final = 5.0
PROFILE_LOOKUP_CONNECT_TIMEOUT: Final = 1.0
FIRST_LOOKUP_WAIT_SECONDS: Final = PROFILE_LOOKUP_TIMEOUT + PROFILE_LOOKUP_CONNECT_TIMEOUT
PROFILE_LOOKUP_RETRY_SECONDS: Final = 60
PROFILE_LOOKUP_WORKERS: Final = 32
PROFILE_CACHE_CAP: Final = 10_000
PROFILE_LOOKUP_FAILED_WARNING: Final = (
    "Could not look up the model behind Bedrock application inference profile %s (%s), so calls to it go unpriced "
    "and a request whose budget thinking it rejects is retried with adaptive thinking until LiteLLM calls "
    "bedrock:GetInferenceProfile again in %d seconds. Grant the deployment's AWS credentials "
    "bedrock:GetInferenceProfile on the profile, or set model_info.base_model on the deployment, to price calls as "
    "and send the thinking shape of the model it fronts."
)
_REQUEST_IDENTITY_KEYS: Final = frozenset({"metadata", "litellm_metadata"})
_AWS_ERROR_TYPE_HEADER: Final = "x-amzn-errortype"
_APPLICATION_INFERENCE_PROFILE_ARN: Final = re.compile(
    r"arn:aws[a-z-]*:bedrock:(?P<region>[a-z0-9-]+):\d{12}:application-inference-profile/[A-Za-z0-9._:-]+"
)
_FOUNDATION_MODEL_MARKER: Final = ":foundation-model/"
PROFILE_LOOKUP_TIMEOUTS: Final = httpx.Timeout(PROFILE_LOOKUP_TIMEOUT, connect=PROFILE_LOOKUP_CONNECT_TIMEOUT)
_LOOKUP_CLAIMS: Final = threading.Lock()


class _ProfileModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    arn: str = Field(alias="modelArn")


class _InferenceProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    models: tuple[_ProfileModel, ...] = ()


class _AwsErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    error_type: str | None = Field(default=None, alias="__type")


@dataclass(frozen=True, slots=True)
class FoundationModelFound:
    model_id: str
    model_arns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProfileLookupFailed:
    reason: str


@dataclass(frozen=True, slots=True)
class _CachedFailure:
    failure: ProfileLookupFailed
    retry_at: float


ProfileLookup: TypeAlias = FoundationModelFound | ProfileLookupFailed
_CachedLookup: TypeAlias = FoundationModelFound | _CachedFailure


@dataclass(frozen=True, slots=True)
class _PendingLookup:
    looked_up: Future[_CachedLookup]


@dataclass(frozen=True, slots=True)
class _ClaimedLookup:
    looked_up: Future[_CachedLookup]


_CacheEntry: TypeAlias = _CachedLookup | _PendingLookup
_UNEXPECTED_LOOKUP_FAILURE: Final = ProfileLookupFailed(reason="the lookup raised an unexpected error")
_LOOKUP_POOL_SHUT_DOWN: Final = ProfileLookupFailed(reason="the lookup pool has shut down")


class ProfileLookupCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, *, ttl: float) -> None: ...


class ProfileLookupPool(Protocol):
    def submit(self, lookup: Callable[[], None], /) -> object: ...


@functools.lru_cache(maxsize=1)
def _lookup_pool(_process_id: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=PROFILE_LOOKUP_WORKERS, thread_name_prefix="bedrock-profile-lookup")


@dataclass(frozen=True, slots=True)
class _ProcessLookupPool:
    def submit(self, lookup: Callable[[], None], /) -> object:
        return _lookup_pool(os.getpid()).submit(lookup)


PROFILE_LOOKUPS: Final = InMemoryCache(max_size_in_memory=PROFILE_CACHE_CAP)
FOUND_PROFILE_MODELS: Final = InMemoryCache(max_size_in_memory=PROFILE_CACHE_CAP)
PROFILES_REJECTING_BUDGET_THINKING: Final = InMemoryCache(max_size_in_memory=PROFILE_CACHE_CAP)
PROFILE_LOOKUP_POOL: Final = _ProcessLookupPool()


class ApplicationInferenceProfileLookup(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_INFERENCE_PROFILE_LOOKUP_SESSION_POLICY

    def __init__(
        self,
        profile_arn: str,
        aws_region_name: str,
        aws_params: Mapping[str, object],
        client: HTTPHandler,
        base_url: str,
        bearer_token: str | None,
    ) -> None:
        super().__init__()
        self.profile_arn: Final = profile_arn
        self._aws_region_name: Final = aws_region_name
        self._aws_params: Final = aws_params
        self._bearer_token: Final = bearer_token
        self._base_url: Final = base_url
        self.asks_aws_control_plane: Final = base_url == bedrock_control_plane_base_url(None, aws_region_name)
        self._client: Final = client
        self.cache_key: Final = (
            f"{profile_arn}#{_credential_fingerprint(aws_params, self._bearer_token, self._base_url)}"
        )

    def foundation_model(self) -> ProfileLookup:
        url: Final = f"{self._base_url}/inference-profiles/{quote(self.profile_arn, safe='')}"
        headers: Final = self._auth_headers(url)
        if isinstance(headers, ProfileLookupFailed):
            return headers
        try:
            response: Final = self._client.get(
                url=url, headers=headers, follow_redirects=False, timeout=PROFILE_LOOKUP_TIMEOUTS
            )
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            return ProfileLookupFailed(reason=type(error).__name__)
        if response.status_code != 200:
            return _http_failure(response)
        try:
            profile: Final = _InferenceProfile.model_validate_json(response.content)
        except ValidationError:
            return ProfileLookupFailed(reason="the response body is not an inference profile")
        model_ids: Final = (model.arn.partition(_FOUNDATION_MODEL_MARKER)[2] for model in profile.models)
        model_id: Final = next((model_id for model_id in model_ids if model_id), None)
        if model_id is None:
            return ProfileLookupFailed(reason="the profile lists no foundation model")
        return FoundationModelFound(model_id=model_id, model_arns=tuple(model.arn for model in profile.models))

    def _auth_headers(self, url: str) -> Mapping[str, str] | ProfileLookupFailed:
        if self._bearer_token is not None:
            return MappingProxyType({"Authorization": f"Bearer {self._bearer_token}"})
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.exceptions import BotoCoreError, ClientError

        request: Final = AWSRequest(method="GET", url=url, data="")
        try:
            credentials: Final = self.resolve_credentials(
                AwsAuthParams.model_validate(self._aws_params), self._aws_region_name, self._aws_params
            )
            SigV4Auth(credentials, "bedrock", self._aws_region_name).add_auth(request)
        except (AwsAuthError, BotoCoreError, ClientError, ValueError) as error:
            return ProfileLookupFailed(reason=type(error).__name__)
        return MappingProxyType({name: str(value) for name, value in request.prepare().headers.items()})


def _http_failure(response: httpx.Response) -> ProfileLookupFailed:
    error_type: Final = _aws_error_type(response)
    status: Final = f"HTTP {response.status_code}"
    return ProfileLookupFailed(reason=status if error_type is None else f"{status} {error_type}")


def _aws_error_type(response: httpx.Response) -> str | None:
    error_type: Final = (
        response.headers[_AWS_ERROR_TYPE_HEADER]
        if _AWS_ERROR_TYPE_HEADER in response.headers
        else _error_body_type(response.content)
    )
    if error_type is None:
        return None
    return error_type.partition(":")[0].rpartition("#")[2] or None


def _error_body_type(content: bytes) -> str | None:
    try:
        return _AwsErrorBody.model_validate_json(content).error_type
    except ValidationError:
        return None


def _param_or_environment(aws_params: Mapping[str, object], key: str, environment_variable: str) -> object:
    value: Final = aws_params.get(key)
    return value if value is not None else os.getenv(environment_variable)


def _caller_session_identity(
    aws_params: Mapping[str, object],
) -> tuple[tuple[AwsSessionTag, ...] | None, str | None] | None:
    assumes_role: Final = bool(_param_or_environment(aws_params, "aws_role_name", "AWS_ROLE_NAME"))
    web_identity_token: Final = _param_or_environment(aws_params, "aws_web_identity_token", "AWS_WEB_IDENTITY_TOKEN")
    if not assumes_role or web_identity_token is not None:
        return None
    return resolve_bedrock_session_identity(aws_params, None, None)


def _credential_fingerprint(aws_params: Mapping[str, object], bearer_token: str | None, base_url: str) -> str:
    signing_inputs: Final = {
        "credentials": {
            key: value for key, value in aws_params.items() if key in AWS_CREDENTIAL_KWARGS_KEYS and value is not None
        },
        "bearer_token": bearer_token,
        "control_plane": base_url,
        "caller_session_identity": _caller_session_identity(aws_params),
    }
    return hashlib.sha256(json.dumps(signing_inputs, sort_keys=True, default=str).encode()).hexdigest()


def profile_lookup_params(
    litellm_params: Mapping[str, object],
    optional_params: Mapping[str, object],
    *,
    api_key: str | None,
    api_base: str | None,
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            **_aws_params(litellm_params),
            **_aws_params(optional_params),
            **{key: value for key, value in litellm_params.items() if key in _REQUEST_IDENTITY_KEYS},
            "ssl_verify": litellm_params.get("ssl_verify"),
            "api_key": api_key,
            "api_base": api_base,
        }
    )


def _aws_params(params: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key in AWS_CREDENTIAL_KWARGS_KEYS and value is not None}


def found_claude_profile_model(model: str, found_models: ProfileLookupCache = FOUND_PROFILE_MODELS) -> str | None:
    return _claude_only(_model_id(_found_model(found_models, strip_bedrock_routing_prefix(model))))


def _claude_only(model_id: str | None) -> str | None:
    if model_id is None or not BedrockModelInfo.get_base_model(model_id).startswith("anthropic"):
        return None
    return model_id


def remember_budget_thinking_rejection(
    model: str, rejecting_profiles: ProfileLookupCache = PROFILES_REJECTING_BUDGET_THINKING
) -> None:
    rejecting_profiles.set_cache(strip_bedrock_routing_prefix(model), True, ttl=math.inf)


def rejects_budget_thinking(
    model: str, rejecting_profiles: ProfileLookupCache = PROFILES_REJECTING_BUDGET_THINKING
) -> bool:
    return rejecting_profiles.get_cache(strip_bedrock_routing_prefix(model)) is True


def model_behind_profile(
    model: str,
    aws_params: Mapping[str, object],
    *,
    client: HTTPHandler | None = None,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    found_models: ProfileLookupCache = FOUND_PROFILE_MODELS,
    lookup_pool: ProfileLookupPool = PROFILE_LOOKUP_POOL,
    clock: Callable[[], float] = time.monotonic,
    first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
) -> str | None:
    found: Final = foundation_model_behind_profile(
        model,
        aws_params,
        wait_seconds=first_lookup_wait_seconds,
        client=client,
        lookups=lookups,
        found_models=found_models,
        lookup_pool=lookup_pool,
        clock=clock,
    )
    return _model_id(found)


def claude_model_behind_profile(
    model: str,
    aws_params: Mapping[str, object],
    *,
    client: HTTPHandler | None = None,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    found_models: ProfileLookupCache = FOUND_PROFILE_MODELS,
    lookup_pool: ProfileLookupPool = PROFILE_LOOKUP_POOL,
    clock: Callable[[], float] = time.monotonic,
    first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
) -> str | None:
    return _claude_only(
        model_behind_profile(
            model,
            aws_params,
            client=client,
            lookups=lookups,
            found_models=found_models,
            lookup_pool=lookup_pool,
            clock=clock,
            first_lookup_wait_seconds=first_lookup_wait_seconds,
        )
    )


async def aclaude_model_behind_profile(
    model: str,
    aws_params: Mapping[str, object],
    *,
    client: HTTPHandler | None = None,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    found_models: ProfileLookupCache = FOUND_PROFILE_MODELS,
    lookup_pool: ProfileLookupPool = PROFILE_LOOKUP_POOL,
    clock: Callable[[], float] = time.monotonic,
    first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
) -> str | None:
    found: Final = await afoundation_model_behind_profile(
        model,
        aws_params,
        wait_seconds=first_lookup_wait_seconds,
        client=client,
        lookups=lookups,
        found_models=found_models,
        lookup_pool=lookup_pool,
        clock=clock,
    )
    return _claude_only(_model_id(found))


def foundation_model_behind_profile(
    model: str,
    aws_params: Mapping[str, object],
    *,
    wait_seconds: float,
    client: HTTPHandler | None = None,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    found_models: ProfileLookupCache = FOUND_PROFILE_MODELS,
    lookup_pool: ProfileLookupPool = PROFILE_LOOKUP_POOL,
    clock: Callable[[], float] = time.monotonic,
) -> FoundationModelFound | None:
    match _look_up(model, aws_params, client, lookups, found_models, lookup_pool, clock):
        case Future() as looked_up:
            return _found(_wait_for_owner(looked_up, wait_seconds))
        case looked_up:
            return _found(looked_up)


async def afoundation_model_behind_profile(
    model: str,
    aws_params: Mapping[str, object],
    *,
    wait_seconds: float,
    client: HTTPHandler | None = None,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    found_models: ProfileLookupCache = FOUND_PROFILE_MODELS,
    lookup_pool: ProfileLookupPool = PROFILE_LOOKUP_POOL,
    clock: Callable[[], float] = time.monotonic,
) -> FoundationModelFound | None:
    match _look_up(model, aws_params, client, lookups, found_models, lookup_pool, clock):
        case Future() as looked_up:
            return _found(await _owner_settles(looked_up, wait_seconds))
        case looked_up:
            return _found(looked_up)


def settled_foundation_model(
    model: str,
    aws_params: Mapping[str, object],
    *,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    found_models: ProfileLookupCache = FOUND_PROFILE_MODELS,
) -> FoundationModelFound | None:
    arn_match: Final = _application_profile_arn(model)
    if arn_match is None:
        return None
    found: Final = _found_model(found_models, arn_match.group(0))
    lookup: Final = None if found is not None else _profile_lookup(arn_match, aws_params, None)
    return found or (None if lookup is None else _found(_cache_entry(lookups, lookup.cache_key)))


def _look_up(
    model: str,
    aws_params: Mapping[str, object],
    client: HTTPHandler | None,
    lookups: ProfileLookupCache,
    found_models: ProfileLookupCache,
    lookup_pool: ProfileLookupPool,
    clock: Callable[[], float],
) -> _CachedLookup | Future[_CachedLookup] | None:
    arn_match: Final = _application_profile_arn(model)
    if arn_match is None:
        return None
    found: Final = _found_model(found_models, arn_match.group(0))
    if found is not None:
        return found
    lookup: Final = _profile_lookup(arn_match, aws_params, client)
    if lookup is None:
        return None
    entry: Final = _cache_entry(lookups, lookup.cache_key)
    if _is_due(entry, clock):
        _start_refresh(lookup, lookups, found_models, lookup_pool, clock)
    match entry if entry is not None else _claim_first_lookup(lookups, lookup.cache_key):
        case FoundationModelFound() | _CachedFailure() as cached:
            return cached
        case _PendingLookup(looked_up=looked_up):
            return looked_up
        case _ClaimedLookup(looked_up=looked_up):
            _start_first_lookup(lookup, lookups, found_models, lookup_pool, clock, looked_up)
            return looked_up


def _application_profile_arn(model: str) -> re.Match[str] | None:
    return _APPLICATION_INFERENCE_PROFILE_ARN.fullmatch(strip_bedrock_routing_prefix(model))


def _found_model(found_models: ProfileLookupCache, profile_arn: str) -> FoundationModelFound | None:
    match found_models.get_cache(profile_arn):
        case FoundationModelFound() as found:
            return found
        case _:
            return None


def _profile_lookup(
    arn_match: re.Match[str], aws_params: Mapping[str, object], client: HTTPHandler | None
) -> ApplicationInferenceProfileLookup | None:
    region: Final = arn_match.group("region")
    api_key: Final = aws_params.get("api_key")
    bearer_token: Final = bedrock_bearer_token(api_key if isinstance(api_key, str) else None)
    base_url: Final = _control_plane_base_url(aws_params, bearer_token, region)
    if base_url is None:
        return None
    return ApplicationInferenceProfileLookup(
        arn_match.group(0),
        region,
        aws_params,
        client if client is not None else _lookup_client(aws_params.get("ssl_verify")),
        base_url,
        bearer_token,
    )


def _lookup_client(ssl_verify: object) -> HTTPHandler:
    if isinstance(ssl_verify, bool | str):
        return _verifying_client(ssl_verify)
    return litellm.module_level_client


@functools.lru_cache(maxsize=16)
def _verifying_client(ssl_verify: bool | str) -> HTTPHandler:
    return HTTPHandler(ssl_verify=ssl_verify)


def _control_plane_base_url(
    aws_params: Mapping[str, object], bearer_token: str | None, aws_region_name: str
) -> str | None:
    configured: Final = (
        None
        if bearer_token is not None
        else configured_bedrock_control_plane_endpoint(aws_params.get("aws_bedrock_control_plane_endpoint"))
    )
    if configured is not None:
        return configured
    if aws_params.get("api_base") or _param_or_environment(
        aws_params, "aws_bedrock_runtime_endpoint", "AWS_BEDROCK_RUNTIME_ENDPOINT"
    ):
        return None
    return bedrock_control_plane_base_url(None, aws_region_name)


def _model_id(looked_up: _CacheEntry | None) -> str | None:
    return looked_up.model_id if isinstance(looked_up, FoundationModelFound) else None


def _found(looked_up: _CacheEntry | None) -> FoundationModelFound | None:
    return looked_up if isinstance(looked_up, FoundationModelFound) else None


def _cache_entry(lookups: ProfileLookupCache, cache_key: str) -> _CacheEntry | None:
    match lookups.get_cache(cache_key):
        case FoundationModelFound() | _CachedFailure() | _PendingLookup() as entry:
            return entry
        case _:
            return None


def _is_due(entry: _CacheEntry | None, clock: Callable[[], float]) -> bool:
    return isinstance(entry, _CachedFailure) and entry.retry_at <= clock()


def _retry_at(clock: Callable[[], float]) -> float:
    return clock() + PROFILE_LOOKUP_RETRY_SECONDS


def _claim_first_lookup(lookups: ProfileLookupCache, cache_key: str) -> _CacheEntry | _ClaimedLookup:
    with _LOOKUP_CLAIMS:
        entry: Final = _cache_entry(lookups, cache_key)
        if entry is not None:
            return entry
        pending: Final = _PendingLookup(looked_up=Future())
        lookups.set_cache(cache_key, pending, ttl=math.inf)
        return _ClaimedLookup(looked_up=pending.looked_up)


def _wait_for_owner(looked_up: Future[_CachedLookup], wait_seconds: float) -> _CachedLookup | None:
    finished, _ = wait((looked_up,), timeout=wait_seconds)
    return looked_up.result() if finished else None


async def _owner_settles(looked_up: Future[_CachedLookup], wait_seconds: float) -> _CachedLookup | None:
    _ = await asyncio.wait((asyncio.wrap_future(looked_up),), timeout=wait_seconds)
    return looked_up.result() if looked_up.done() else None


def _start_first_lookup(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    found_models: ProfileLookupCache,
    lookup_pool: ProfileLookupPool,
    clock: Callable[[], float],
    looked_up: Future[_CachedLookup],
) -> None:
    try:
        _ = lookup_pool.submit(
            functools.partial(
                _on_the_pool,
                lookup,
                functools.partial(_own_first_lookup, lookup, lookups, found_models, clock, looked_up),
            )
        )
    except RuntimeError:
        _ = _settle(
            looked_up,
            _store(lookup, lookups, found_models, clock, _LOOKUP_POOL_SHUT_DOWN, previous_reason=None),
        )


def _own_first_lookup(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    found_models: ProfileLookupCache,
    clock: Callable[[], float],
    looked_up: Future[_CachedLookup],
) -> _CachedLookup:
    try:
        return _settle(
            looked_up,
            _store(lookup, lookups, found_models, clock, lookup.foundation_model(), previous_reason=None),
        )
    finally:
        if not looked_up.done():
            _settle(
                looked_up,
                _store(lookup, lookups, found_models, clock, _UNEXPECTED_LOOKUP_FAILURE, previous_reason=None),
            )


def _settle(looked_up: Future[_CachedLookup], stored: _CachedLookup) -> _CachedLookup:
    looked_up.set_result(stored)
    return stored


def _start_refresh(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    found_models: ProfileLookupCache,
    lookup_pool: ProfileLookupPool,
    clock: Callable[[], float],
) -> None:
    with _LOOKUP_CLAIMS:
        cached: Final = _cache_entry(lookups, lookup.cache_key)
        if not isinstance(cached, _CachedFailure) or not _is_due(cached, clock):
            return
        lookups.set_cache(lookup.cache_key, replace(cached, retry_at=_retry_at(clock)), ttl=math.inf)
    with contextlib.suppress(RuntimeError):
        lookup_pool.submit(
            functools.partial(
                _on_the_pool,
                lookup,
                functools.partial(_refresh, lookup, lookups, found_models, clock, cached.failure.reason),
            )
        )


def _on_the_pool(lookup: ApplicationInferenceProfileLookup, look_up: Callable[[], object]) -> None:
    try:
        _ = look_up()
    except Exception:  # noqa: BLE001  # a lookup on the pool has no caller to raise to
        verbose_logger.exception(
            "Looking up the model behind Bedrock application inference profile %s failed", lookup.profile_arn
        )


def _refresh(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    found_models: ProfileLookupCache,
    clock: Callable[[], float],
    previous_reason: str,
) -> None:
    _ = _store(lookup, lookups, found_models, clock, lookup.foundation_model(), previous_reason=previous_reason)


def _store(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    found_models: ProfileLookupCache,
    clock: Callable[[], float],
    looked_up: ProfileLookup,
    *,
    previous_reason: str | None,
) -> _CachedLookup:
    match looked_up:
        case FoundationModelFound():
            if lookup.asks_aws_control_plane:
                found_models.set_cache(lookup.profile_arn, looked_up, ttl=math.inf)
            lookups.set_cache(lookup.cache_key, looked_up, ttl=math.inf)
            return looked_up
        case ProfileLookupFailed(reason=reason):
            failed: Final = _CachedFailure(failure=looked_up, retry_at=_retry_at(clock))
            lookups.set_cache(lookup.cache_key, failed, ttl=math.inf)
            if reason != previous_reason:
                _warn_lookup_failed(lookup.profile_arn, looked_up)
            return failed


def _warn_lookup_failed(profile_arn: str, failure: ProfileLookupFailed) -> None:
    verbose_logger.warning(PROFILE_LOOKUP_FAILED_WARNING, profile_arn, failure.reason, PROFILE_LOOKUP_RETRY_SECONDS)
