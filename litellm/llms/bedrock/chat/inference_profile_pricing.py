import asyncio
import concurrent.futures
import contextvars
import hashlib
import math
import re
import threading
import time
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Final, Protocol, TypeAlias, TypeVar
from urllib.parse import quote

import httpx
from cachetools import LRUCache, TLRUCache
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm._logging import verbose_logger
from litellm.cost.shared.model_resolution import (
    cached_cost_map_key,
    cost_map_key_prices_anything,
    raw_cost_map_entry,
)
from litellm.litellm_core_utils.aws_partition import get_bedrock_host_region
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.stream_ttft_timeout import stream_ttft_seconds
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, bedrock_bearer_token, sign_aws_request
from litellm.llms.bedrock.common_utils import (
    BedrockModelInfo,
    bedrock_control_plane_base_url,
    strip_bedrock_routing_prefix,
)
from litellm.llms.custom_httpx.first_output_deadline import outside_first_output_deadline
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.bedrock import AWS_AUTH_PARAM_KEYS, AwsAuthParams
from litellm.types.utils import LlmProviders

INFERENCE_PROFILE_LOOKUP_TIMEOUT: Final = 5.0
INFERENCE_PROFILE_LOOKUP_PENDING_SECONDS: Final = 2 * INFERENCE_PROFILE_LOOKUP_TIMEOUT
INFERENCE_PROFILE_CALL_WAIT_SECONDS: Final = 1.0
INFERENCE_PROFILE_LOOKUP_RETRY_SECONDS: Final = 600.0
INFERENCE_PROFILE_CACHE_SIZE: Final = 1000
INFERENCE_PROFILE_LOOKUPS_IN_FLIGHT: Final = 16

_APPLICATION_PROFILE_ARN: Final = re.compile(
    r"(?:\A|/)(?P<arn>arn:aws(?:-[a-z0-9-]+)?:bedrock:(?P<region>[a-z0-9-]+):[0-9]{12}:"
    r"application-inference-profile/[a-z0-9]+)\Z"
)
_FOUNDATION_MODEL_ARN: Final = re.compile(
    r"\Aarn:aws(?:-[a-z0-9-]+)?:bedrock:(?P<region>[a-z0-9-]*):[0-9]*:foundation-model/(?P<model_id>[^/]+)\Z"
)
_GEO_BY_REGION_PREFIX: Final = (("us-gov-", "us-gov"), ("us-", "us"), ("eu-", "eu"), ("ca-", "ca"), ("ap-", "apac"))
_JAPAN_REGIONS: Final = frozenset({"ap-northeast-1", "ap-northeast-3"})
_AUSTRALIA_REGIONS: Final = frozenset({"ap-southeast-2", "ap-southeast-4"})
_LOOKUP_FAILED_WARNING: Final = (
    "LiteLLM could not look up the model behind Bedrock application inference profile %s (%s), so it cannot price "
    "calls to it. Allow bedrock:GetInferenceProfile on the profile for the AWS identity LiteLLM calls Bedrock with, "
    "or set base_model on the deployment to the model the profile runs."
)

_Dispatched = TypeVar("_Dispatched")


class _ProfileModelArn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    arn: str = Field(alias="modelArn")


class _InferenceProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    models: tuple[_ProfileModelArn, ...] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class _ProfileKey:
    arn: str
    identity: str


@dataclass(frozen=True, slots=True)
class PricedModel:
    model_id: str


@dataclass(frozen=True, slots=True)
class ProfileLookupFailure:
    reason: str


ProfileLookup: TypeAlias = PricedModel | ProfileLookupFailure


class PricedLogging(Protocol):
    def price_as_base_model(self, base_model: str) -> None: ...


def _region_geo(region: str) -> str:
    return next((geo for prefix, geo in _GEO_BY_REGION_PREFIX if region.startswith(prefix)), "global")


def _geo_prefixes(regions: frozenset[str]) -> tuple[str, ...]:
    geos: Final = frozenset(_region_geo(region) for region in regions)
    geo: Final = next(iter(geos)) if len(geos) == 1 else "global"
    if geo != "apac":
        return (geo,)
    japan: Final = ("jp",) if regions <= _JAPAN_REGIONS else ()
    australia: Final = ("au",) if regions <= _AUSTRALIA_REGIONS else ()
    return (*japan, *australia, "apac")


def _priced_model_id(model_id: str, regions: frozenset[str]) -> str:
    if len(regions) == 1 and "" not in regions:
        return model_id
    geo_ids: Final = (f"{geo}.{model_id}" for geo in _geo_prefixes(regions))
    return next((geo_id for geo_id in geo_ids if raw_cost_map_entry(geo_id) is not None), model_id)


def profile_lookup_from_response(response: httpx.Response) -> ProfileLookup:
    if not response.is_success:
        return ProfileLookupFailure(f"GetInferenceProfile answered {response.status_code}: {response.text[:300]}")
    try:
        profile: Final = _InferenceProfile.model_validate_json(response.content)
    except ValidationError as error:
        return ProfileLookupFailure(f"GetInferenceProfile answered a body without models: {error.error_count()} errors")
    foundation_models: Final = tuple(_FOUNDATION_MODEL_ARN.match(model.arn) for model in profile.models)
    matched: Final = tuple(match for match in foundation_models if match is not None)
    model_ids: Final = frozenset(match["model_id"] for match in matched)
    if len(matched) != len(foundation_models) or len(model_ids) != 1:
        return ProfileLookupFailure("the profile does not route to exactly one foundation model")
    return PricedModel(_priced_model_id(next(iter(model_ids)), frozenset(match["region"] for match in matched)))


def _model_id_of(lookup: ProfileLookup) -> str | None:
    match lookup:
        case PricedModel(model_id=model_id):
            return model_id
        case ProfileLookupFailure():
            return None


def _spawn_daemon(run: Callable[[], None]) -> None:
    threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True).start()


class InferenceProfileModels:
    def __init__(
        self,
        max_profiles: int,
        retry_seconds: float,
        pending_seconds: float,
        wait_seconds: float,
        clock: Callable[[], float],
        spawn: Callable[[Callable[[], None]], None] = _spawn_daemon,
        max_in_flight: int = INFERENCE_PROFILE_LOOKUPS_IN_FLIGHT,
    ) -> None:
        self._spawn: Final = spawn
        self._in_flight: Final = threading.BoundedSemaphore(max_in_flight)
        self._retry_seconds: Final = retry_seconds
        self._pending_seconds: Final = pending_seconds
        self._wait_seconds: Final = wait_seconds
        self._lookups: Final[TLRUCache[_ProfileKey, concurrent.futures.Future[ProfileLookup], float]] = TLRUCache(
            max_profiles, self._expires_at, clock
        )
        self._warned: Final[LRUCache[_ProfileKey, bool]] = LRUCache(max_profiles)
        self._lock: Final = threading.Lock()

    def _expires_at(self, _key: _ProfileKey, lookup: concurrent.futures.Future[ProfileLookup], now: float) -> float:
        if not lookup.done():
            return now + self._pending_seconds
        return math.inf if isinstance(lookup.result(), PricedModel) else now + self._retry_seconds

    def _claim(self, key: _ProfileKey) -> tuple[concurrent.futures.Future[ProfileLookup], bool]:
        with self._lock:
            known: Final = self._lookups.get(key)
            if known is not None:
                return known, False
            pending: Final[concurrent.futures.Future[ProfileLookup]] = concurrent.futures.Future()
            pending.set_running_or_notify_cancel()
            self._lookups[key] = pending
            return pending, True

    def _settle(
        self, key: _ProfileKey, pending: concurrent.futures.Future[ProfileLookup], outcome: ProfileLookup
    ) -> None:
        with self._lock:
            pending.set_result(outcome)
            if self._lookups.get(key) in (None, pending):
                self._lookups[key] = pending
            first_failure: Final = isinstance(outcome, ProfileLookupFailure) and key not in self._warned
            if first_failure:
                self._warned[key] = True
        if isinstance(outcome, ProfileLookupFailure) and first_failure:
            verbose_logger.warning(_LOOKUP_FAILED_WARNING, key.arn, outcome.reason)

    def _abandon(
        self, key: _ProfileKey, pending: concurrent.futures.Future[ProfileLookup], outcome: ProfileLookupFailure
    ) -> None:
        with self._lock:
            if self._lookups.get(key) is pending:
                self._lookups.pop(key, None)
        pending.set_result(outcome)

    def _run(
        self, key: _ProfileKey, pending: concurrent.futures.Future[ProfileLookup], lookup: Callable[[], ProfileLookup]
    ) -> None:
        try:
            outcome: Final = lookup()
        except BaseException:
            self._abandon(key, pending, ProfileLookupFailure("the lookup was interrupted"))
            raise
        finally:
            self._in_flight.release()
        self._settle(key, pending, outcome)

    def _start(self, key: _ProfileKey, lookup: Callable[[], ProfileLookup]) -> concurrent.futures.Future[ProfileLookup]:
        pending, owner = self._claim(key)
        if not owner:
            return pending
        if not self._in_flight.acquire(blocking=False):
            self._abandon(key, pending, ProfileLookupFailure("too many profile lookups are already running"))
            return pending
        try:
            self._spawn(partial(self._run, key, pending, lookup))
        except RuntimeError as error:
            self._in_flight.release()
            self._abandon(key, pending, ProfileLookupFailure(repr(error)))
        return pending

    def model_id(self, arn: str, lookup: Callable[[], ProfileLookup], identity: str = "") -> str | None:
        pending: Final = self._start(_ProfileKey(arn, identity), lookup)
        try:
            return _model_id_of(pending.result(timeout=self._wait_seconds))
        except concurrent.futures.TimeoutError:
            return None

    def settled_model_id(self, arn: str, identity: str = "") -> str | None:
        with self._lock:
            known: Final = self._lookups.get(_ProfileKey(arn, identity))
        return _model_id_of(known.result()) if known is not None and known.done() else None

    async def amodel_id(self, arn: str, lookup: Callable[[], ProfileLookup], identity: str = "") -> str | None:
        pending: Final = self._start(_ProfileKey(arn, identity), lookup)
        try:
            return _model_id_of(await asyncio.wait_for(asyncio.wrap_future(pending), self._wait_seconds))
        except asyncio.TimeoutError:
            return None

    def started_model_id(self, arn: str, lookup: Callable[[], ProfileLookup], identity: str = "") -> str | None:
        pending: Final = self._start(_ProfileKey(arn, identity), lookup)
        return _model_id_of(pending.result()) if pending.done() else None


INFERENCE_PROFILE_MODELS: Final = InferenceProfileModels(
    INFERENCE_PROFILE_CACHE_SIZE,
    INFERENCE_PROFILE_LOOKUP_RETRY_SECONDS,
    INFERENCE_PROFILE_LOOKUP_PENDING_SECONDS,
    INFERENCE_PROFILE_CALL_WAIT_SECONDS,
    time.monotonic,
)


@dataclass(frozen=True, slots=True)
class _SignedLookup:
    url: str
    headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ApplicationProfilePricing:
    arn: str
    profile_region: str
    model: str
    request_params: Mapping[str, object]
    litellm_params: Mapping[str, object]
    api_key: str | None
    client: HTTPHandler | None
    models: InferenceProfileModels
    identity: str
    rate_key: str | None
    waits_for_lookup: bool

    def _control_plane_endpoint(self) -> object:
        return self.request_params.get("aws_bedrock_control_plane_endpoint") or self.litellm_params.get(
            "aws_bedrock_control_plane_endpoint"
        )

    def _signed_lookup(self) -> _SignedLookup:
        bearer_token: Final = bedrock_bearer_token(self.api_key)
        base_url: Final = bedrock_control_plane_base_url(
            None if bearer_token is not None else self._control_plane_endpoint(),
            self.profile_region,
        )
        url: Final = f"{base_url}/inference-profiles/{quote(self.arn, safe='')}"
        if bearer_token is not None:
            return _SignedLookup(url, MappingProxyType({"Authorization": f"Bearer {bearer_token}"}))
        aws: Final = BaseAWSLLM()
        credentials: Final = partial(
            aws.resolve_credentials,
            AwsAuthParams.model_validate(self.request_params),
            aws.get_aws_region_name(dict(self.request_params), self.model),
            self.litellm_params,
        )
        prepared: Final = sign_aws_request(
            "GET", credentials, "bedrock", get_bedrock_host_region(url) or self.profile_region, url, "", {}
        )
        return _SignedLookup(url, MappingProxyType({name: str(value) for name, value in prepared.headers.items()}))

    def _ssl_verify(self) -> bool | str | None:
        verify: Final = self.litellm_params.get("ssl_verify")
        return verify if isinstance(verify, bool | str) else None

    def _get(self, signed: _SignedLookup) -> httpx.Response:
        if self.client is not None:
            return self.client.get(
                url=signed.url, headers=signed.headers, follow_redirects=False, timeout=INFERENCE_PROFILE_LOOKUP_TIMEOUT
            )
        owned: Final = HTTPHandler(timeout=INFERENCE_PROFILE_LOOKUP_TIMEOUT, ssl_verify=self._ssl_verify())
        try:
            return owned.get(url=signed.url, headers=signed.headers, follow_redirects=False)
        finally:
            owned.close()

    def _lookup(self) -> ProfileLookup:
        try:
            with outside_first_output_deadline():
                response: Final = self._get(self._signed_lookup())
        except Exception as error:  # noqa: BLE001  # a failed price lookup must never fail the call it prices
            return ProfileLookupFailure(repr(error))
        return profile_lookup_from_response(response)

    def _started_model_id(self) -> str | None:
        return self.rate_key or self.models.started_model_id(self.arn, self._lookup, self.identity)

    async def amodel_id(self) -> str | None:
        if not self.waits_for_lookup:
            return self._started_model_id()
        return self.rate_key or await self.models.amodel_id(self.arn, self._lookup, self.identity)

    def settled_model_id(self) -> str | None:
        return self.rate_key or self.models.settled_model_id(self.arn, self.identity)

    def price(self, logging: PricedLogging) -> None:
        model_id: Final = (
            self.rate_key or self.models.model_id(self.arn, self._lookup, self.identity)
            if self.waits_for_lookup
            else self._started_model_id()
        )
        if model_id is not None:
            logging.price_as_base_model(model_id)

    def price_if_settled(self, logging: PricedLogging, response: _Dispatched) -> _Dispatched:
        model_id: Final = self.settled_model_id()
        if model_id is not None:
            logging.price_as_base_model(model_id)
        return response

    async def price_around(
        self, logging: PricedLogging, dispatched: Coroutine[object, object, _Dispatched]
    ) -> _Dispatched:
        try:
            model_id: Final = await self.amodel_id()
        except BaseException:
            dispatched.close()
            raise
        if model_id is not None:
            logging.price_as_base_model(model_id)
        return self.price_if_settled(logging, await dispatched)


def _credential_identity(request_params: Mapping[str, object], api_key: str | None) -> str:
    credentials: Final = (api_key, tuple(request_params.get(key) for key in AWS_AUTH_PARAM_KEYS))
    return hashlib.sha256(repr(credentials).encode()).hexdigest()


def _invoked_profile_arn(model: str, invoked_model_id: object) -> re.Match[str] | None:
    invoked: Final = model if invoked_model_id is None else invoked_model_id
    return _APPLICATION_PROFILE_ARN.search(invoked) if isinstance(invoked, str) else None


def waits_for_profile_lookup(stream: object, call_kwargs: Mapping[str, object]) -> bool:
    configured_first_output_deadline: Final = (
        stream_ttft_seconds(call_kwargs.get("stream_ttft_timeout")) is not None
        and call_kwargs.get("client_side_stream_ttft_timeout") is not True
    )
    return not (bool(stream) and configured_first_output_deadline)


def application_profile_pricing(
    model: str,
    request_params: Mapping[str, object],
    litellm_params: Mapping[str, object],
    api_key: str | None,
    client: HTTPHandler | AsyncHTTPHandler | None,
    models: InferenceProfileModels = INFERENCE_PROFILE_MODELS,
    waits_for_lookup: bool = True,
) -> ApplicationProfilePricing | None:
    invoked_model_id: Final = request_params.get("model_id")
    match: Final = _invoked_profile_arn(model, invoked_model_id)
    if match is None:
        return None
    model_rate_key: Final = _rate_key((model, strip_bedrock_routing_prefix(model)))
    if model_rate_key is not None and invoked_model_id is not None:
        return None
    arn: Final = match["arn"]
    return ApplicationProfilePricing(
        arn=arn,
        profile_region=match["region"],
        model=model,
        request_params=MappingProxyType(dict(request_params)),
        litellm_params=MappingProxyType(dict(litellm_params)),
        api_key=api_key,
        client=client if isinstance(client, HTTPHandler) else None,
        models=models,
        identity=_credential_identity(request_params, api_key),
        rate_key=model_rate_key or _rate_key((arn, f"bedrock/{arn}", f"bedrock/converse/{arn}")),
        waits_for_lookup=waits_for_lookup,
    )


def _rate_key(names: tuple[str, ...]) -> str | None:
    keys: Final = (cached_cost_map_key(name, LlmProviders.BEDROCK.value) for name in dict.fromkeys(names))
    return next((key for key in keys if key is not None and cost_map_key_prices_anything(key)), None)


def priced_by_profile(model: str, invoked_model_id: object) -> bool:
    return (
        BedrockModelInfo.get_bedrock_route(model) in ("invoke", "converse")
        and _invoked_profile_arn(model, invoked_model_id) is not None
    )


def request_profile_pricing(
    model: str, provider: str | None, request: Mapping[str, object]
) -> ApplicationProfilePricing | None:
    if provider != LlmProviders.BEDROCK.value or not priced_by_profile(model, request.get("model_id")):
        return None
    client: Final = request.get("client")
    return application_profile_pricing(
        model,
        request,
        request,
        optional_str(request.get("api_key")),
        client if isinstance(client, HTTPHandler) else None,
        waits_for_lookup=waits_for_profile_lookup(request.get("stream"), request),
    )
