import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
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
from litellm.llms.bedrock.web_identity_session_policy import (
    BEDROCK_INFERENCE_PROFILE_LOOKUP_SESSION_POLICY,
    WebIdentitySessionPolicy,
)
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.llms.bedrock import AwsAuthParams

PROFILE_LOOKUP_TIMEOUT: Final = 5.0
FAILED_PROFILE_LOOKUP_RETRY_SECONDS: Final = 3600
PROFILE_LOOKUP_FAILED_WARNING: Final = (
    "Could not look up the model behind Bedrock application inference profile %s (%s), so its thinking shape "
    "is picked from the profile ARN alone. Grant bedrock:GetInferenceProfile on the profile, or set "
    "model_info.base_model on the deployment, to send the thinking shape that model takes."
)
_APPLICATION_INFERENCE_PROFILE_ARN: Final = re.compile(
    r"arn:aws[a-z-]*:bedrock:(?P<region>[a-z0-9-]+):\d{12}:application-inference-profile/[A-Za-z0-9._:-]+"
)
_FOUNDATION_MODEL_MARKER: Final = ":foundation-model/"
_REQUEST_IDENTITY_KEYS: Final = frozenset({"metadata", "litellm_metadata"})
_LOOKUP_LOCK: Final = threading.Lock()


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


ProfileLookup: TypeAlias = FoundationModelFound | ProfileLookupFailed


class ProfileLookupCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object, *, ttl: float) -> None: ...


PROFILE_LOOKUPS: Final = InMemoryCache(default_ttl=FAILED_PROFILE_LOOKUP_RETRY_SECONDS)


class ApplicationInferenceProfileLookup(BaseAWSLLM):
    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_INFERENCE_PROFILE_LOOKUP_SESSION_POLICY

    def __init__(
        self, profile_arn: str, aws_region_name: str, aws_params: Mapping[str, object], client: HTTPHandler
    ) -> None:
        super().__init__()
        self._profile_arn: Final = profile_arn
        self._aws_region_name: Final = aws_region_name
        self._aws_params: Final = aws_params
        api_key: Final = aws_params.get("api_key")
        self._bearer_token: Final = bedrock_bearer_token(api_key if isinstance(api_key, str) else None)
        self._base_url: Final = bedrock_control_plane_base_url(
            None if self._bearer_token is not None else aws_params.get("aws_bedrock_control_plane_endpoint"),
            aws_region_name,
        )
        self._client: Final = client

    def foundation_model(self) -> ProfileLookup:
        url: Final = f"{self._base_url}/inference-profiles/{quote(self._profile_arn, safe='')}"
        headers: Final = self._auth_headers(url)
        if isinstance(headers, ProfileLookupFailed):
            return headers
        try:
            response: Final = self._client.get(
                url=url, headers=headers, follow_redirects=False, timeout=PROFILE_LOOKUP_TIMEOUT
            )
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            return ProfileLookupFailed(reason=type(error).__name__)
        if response.status_code != 200:
            return ProfileLookupFailed(reason=f"HTTP {response.status_code}")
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
) -> str | None:
    profile_arn: Final = strip_bedrock_routing_prefix(model)
    arn_match: Final = _APPLICATION_INFERENCE_PROFILE_ARN.fullmatch(profile_arn)
    if arn_match is None:
        return None
    looked_up: Final = _cached_lookup(lookups, profile_arn) or _lookup_once(
        profile_arn, arn_match.group("region"), aws_params, client, lookups
    )
    match looked_up:
        case FoundationModelFound(model_id=model_id):
            return model_id
        case ProfileLookupFailed():
            return None


def _cached_lookup(lookups: ProfileLookupCache, profile_arn: str) -> ProfileLookup | None:
    match lookups.get_cache(profile_arn):
        case FoundationModelFound() | ProfileLookupFailed() as cached:
            return cached
        case _:
            return None


def _lookup_once(
    profile_arn: str,
    aws_region_name: str,
    aws_params: Mapping[str, object],
    client: HTTPHandler | None,
    lookups: ProfileLookupCache,
) -> ProfileLookup:
    with _LOOKUP_LOCK:
        cached: Final = _cached_lookup(lookups, profile_arn)
        if cached is not None:
            return cached
        looked_up: Final = ApplicationInferenceProfileLookup(
            profile_arn, aws_region_name, aws_params, client if client is not None else litellm.module_level_client
        ).foundation_model()
        match looked_up:
            case FoundationModelFound():
                lookups.set_cache(profile_arn, looked_up, ttl=math.inf)
            case ProfileLookupFailed(reason=reason):
                lookups.set_cache(profile_arn, looked_up, ttl=FAILED_PROFILE_LOOKUP_RETRY_SECONDS)
                verbose_logger.warning(PROFILE_LOOKUP_FAILED_WARNING, profile_arn, reason)
        return looked_up
