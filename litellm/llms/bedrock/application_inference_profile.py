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
    is_bedrock_application_inference_profile_arn,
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
FAILED_PROFILE_LOOKUP_RETRY_SECONDS: Final = 300
TRANSIENT_PROFILE_LOOKUP_RETRY_SECONDS: Final = 60
PROFILE_REFRESH_WORKERS: Final = 2
PROFILE_LOOKUP_FAILED_WARNING: Final = (
    "Could not look up the model behind Bedrock application inference profile %s (%s), so its thinking shape "
    "is picked from the profile ARN alone. Grant the deployment's AWS credentials bedrock:GetInferenceProfile on "
    "the profile, or set model_info.base_model on the deployment, to send the thinking shape that model takes."
)
_APPLICATION_INFERENCE_PROFILE_ARN: Final = re.compile(
    r"arn:aws[a-z-]*:bedrock:(?P<region>[a-z0-9-]+):\d{12}:application-inference-profile/[A-Za-z0-9._:-]+"
)
_FOUNDATION_MODEL_MARKER: Final = ":foundation-model/"
_REQUEST_IDENTITY_KEYS: Final = frozenset({"metadata", "litellm_metadata"})
_LOOKUP_TIMEOUTS: Final = httpx.Timeout(PROFILE_LOOKUP_TIMEOUT, connect=PROFILE_LOOKUP_CONNECT_TIMEOUT)
_LOOKUP_CLAIMS: Final = threading.Lock()


class _ProfileModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    arn: str = Field(alias="modelArn")


class _InferenceProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    models: tuple[_ProfileModel, ...] = ()


@dataclass(frozen=True, slots=True)
class FoundationModelFound:
    model_id: str


@dataclass(frozen=True, slots=True)
class ProfileLookupFailed:
    reason: str
    retry_after_seconds: int = FAILED_PROFILE_LOOKUP_RETRY_SECONDS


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
_UNEXPECTED_LOOKUP_FAILURE: Final = ProfileLookupFailed(
    reason="the lookup raised an unexpected error", retry_after_seconds=TRANSIENT_PROFILE_LOOKUP_RETRY_SECONDS
)


class ProfileLookupCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, *, ttl: float) -> None: ...


class ProfileRefreshes(Protocol):
    def submit(self, refresh: Callable[[], None], /) -> object: ...


@functools.lru_cache(maxsize=1)
def _refresh_pool(_process_id: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=PROFILE_REFRESH_WORKERS, thread_name_prefix="bedrock-profile-lookup")


@dataclass(frozen=True, slots=True)
class _ProcessRefreshPool:
    def submit(self, refresh: Callable[[], None], /) -> object:
        return _refresh_pool(os.getpid()).submit(refresh)


PROFILE_LOOKUPS: Final = InMemoryCache()
PROFILE_REFRESHES: Final = _ProcessRefreshPool()


class ApplicationInferenceProfileLookup(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_INFERENCE_PROFILE_LOOKUP_SESSION_POLICY

    def __init__(
        self, profile_arn: str, aws_region_name: str, aws_params: Mapping[str, object], client: HTTPHandler
    ) -> None:
        super().__init__()
        self.profile_arn: Final = profile_arn
        self._aws_region_name: Final = aws_region_name
        self._aws_params: Final = aws_params
        api_key: Final = aws_params.get("api_key")
        self._bearer_token: Final = bedrock_bearer_token(api_key if isinstance(api_key, str) else None)
        self._base_url: Final = bedrock_control_plane_base_url(
            None if self._bearer_token is not None else aws_params.get("aws_bedrock_control_plane_endpoint"),
            aws_region_name,
        )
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
                url=url, headers=headers, follow_redirects=False, timeout=_LOOKUP_TIMEOUTS
            )
        except httpx.TransportError as error:
            return ProfileLookupFailed(
                reason=type(error).__name__, retry_after_seconds=TRANSIENT_PROFILE_LOOKUP_RETRY_SECONDS
            )
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            return ProfileLookupFailed(reason=type(error).__name__)
        if response.status_code != 200:
            return _http_failure(response.status_code)
        try:
            profile: Final = _InferenceProfile.model_validate_json(response.content)
        except ValidationError:
            return ProfileLookupFailed(reason="the response body is not an inference profile")
        model_ids: Final = (model.arn.partition(_FOUNDATION_MODEL_MARKER)[2] for model in profile.models)
        model_id: Final = next((model_id for model_id in model_ids if model_id), None)
        if model_id is None:
            return ProfileLookupFailed(reason="the profile lists no foundation model")
        return FoundationModelFound(model_id=model_id)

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


def _http_failure(status_code: int) -> ProfileLookupFailed:
    reason: Final = f"HTTP {status_code}"
    if status_code == 429 or status_code >= 500:
        return ProfileLookupFailed(reason=reason, retry_after_seconds=TRANSIENT_PROFILE_LOOKUP_RETRY_SECONDS)
    return ProfileLookupFailed(reason=reason)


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


def needs_application_profile_lookup(
    model: str, *, custom_llm_provider: str | None, base_model: str | None, asks_for_thinking: bool
) -> bool:
    return (
        custom_llm_provider == "bedrock"
        and asks_for_thinking
        and not base_model
        and BedrockModelInfo.get_bedrock_route(model) == "converse"
        and is_bedrock_application_inference_profile_arn(strip_bedrock_routing_prefix(model))
    )


def foundation_model_for_thinking_request(
    model: str,
    *,
    custom_llm_provider: str | None,
    base_model: str | None,
    asks_for_thinking: bool,
    request_kwargs: Mapping[str, object],
    api_key: str | None,
) -> str | None:
    if not needs_application_profile_lookup(
        model, custom_llm_provider=custom_llm_provider, base_model=base_model, asks_for_thinking=asks_for_thinking
    ):
        return None
    identity_keys: Final = AWS_CREDENTIAL_KWARGS_KEYS | _REQUEST_IDENTITY_KEYS
    aws_params: Final = MappingProxyType(
        {
            **{key: value for key, value in request_kwargs.items() if key in identity_keys},
            "api_key": api_key,
        }
    )
    return foundation_model_behind_profile(model, aws_params)


def foundation_model_behind_profile(
    model: str,
    aws_params: Mapping[str, object],
    *,
    client: HTTPHandler | None = None,
    lookups: ProfileLookupCache = PROFILE_LOOKUPS,
    refreshes: ProfileRefreshes = PROFILE_REFRESHES,
    clock: Callable[[], float] = time.monotonic,
    first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
) -> str | None:
    profile_arn: Final = strip_bedrock_routing_prefix(model)
    arn_match: Final = _APPLICATION_INFERENCE_PROFILE_ARN.fullmatch(profile_arn)
    if arn_match is None:
        return None
    lookup: Final = ApplicationInferenceProfileLookup(
        profile_arn,
        arn_match.group("region"),
        aws_params,
        client if client is not None else litellm.module_level_client,
    )
    entry: Final = _cache_entry(lookups, lookup.cache_key)
    if _is_due(entry, clock):
        _start_refresh(lookup, lookups, refreshes, clock)
    match entry if entry is not None else _claim_first_lookup(lookups, lookup.cache_key):
        case FoundationModelFound() | _CachedFailure() as cached:
            return _model_id(cached)
        case _PendingLookup(looked_up=looked_up):
            return _model_id(_wait_for_owner(looked_up, first_lookup_wait_seconds))
        case _ClaimedLookup(looked_up=looked_up):
            return _model_id(_own_first_lookup(lookup, lookups, clock, looked_up))


def _model_id(looked_up: _CachedLookup | None) -> str | None:
    return looked_up.model_id if isinstance(looked_up, FoundationModelFound) else None


def _cache_entry(lookups: ProfileLookupCache, cache_key: str) -> _CacheEntry | None:
    match lookups.get_cache(cache_key):
        case FoundationModelFound() | _CachedFailure() | _PendingLookup() as entry:
            return entry
        case _:
            return None


def _is_due(entry: _CacheEntry | None, clock: Callable[[], float]) -> bool:
    return isinstance(entry, _CachedFailure) and entry.retry_at <= clock()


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


def _own_first_lookup(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    clock: Callable[[], float],
    looked_up: Future[_CachedLookup],
) -> _CachedLookup:
    try:
        return _settle(looked_up, _store(lookup, lookups, clock, lookup.foundation_model(), previous_reason=None))
    finally:
        if not looked_up.done():
            _settle(looked_up, _store(lookup, lookups, clock, _UNEXPECTED_LOOKUP_FAILURE, previous_reason=None))


def _settle(looked_up: Future[_CachedLookup], stored: _CachedLookup) -> _CachedLookup:
    looked_up.set_result(stored)
    return stored


def _start_refresh(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    refreshes: ProfileRefreshes,
    clock: Callable[[], float],
) -> None:
    with _LOOKUP_CLAIMS:
        cached: Final = _cache_entry(lookups, lookup.cache_key)
        if not isinstance(cached, _CachedFailure) or cached.retry_at > clock():
            return
        lookups.set_cache(
            lookup.cache_key, replace(cached, retry_at=clock() + cached.failure.retry_after_seconds), ttl=math.inf
        )
    with contextlib.suppress(RuntimeError):
        refreshes.submit(functools.partial(_refresh, lookup, lookups, clock, cached.failure.reason))


def _refresh(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    clock: Callable[[], float],
    previous_reason: str,
) -> None:
    try:
        looked_up: Final = lookup.foundation_model()
    except Exception:  # noqa: BLE001  # a background refresh has no caller to raise to
        verbose_logger.exception(
            "Refreshing the model behind Bedrock application inference profile %s failed", lookup.profile_arn
        )
        return
    _store(lookup, lookups, clock, looked_up, previous_reason=previous_reason)


def _store(
    lookup: ApplicationInferenceProfileLookup,
    lookups: ProfileLookupCache,
    clock: Callable[[], float],
    looked_up: ProfileLookup,
    *,
    previous_reason: str | None,
) -> _CachedLookup:
    match looked_up:
        case FoundationModelFound():
            lookups.set_cache(lookup.cache_key, looked_up, ttl=math.inf)
            return looked_up
        case ProfileLookupFailed(reason=reason, retry_after_seconds=retry_after_seconds):
            failed: Final = _CachedFailure(failure=looked_up, retry_at=clock() + retry_after_seconds)
            lookups.set_cache(lookup.cache_key, failed, ttl=math.inf)
            if reason != previous_reason:
                verbose_logger.warning(PROFILE_LOOKUP_FAILED_WARNING, lookup.profile_arn, reason)
            return failed
