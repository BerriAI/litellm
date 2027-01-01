import asyncio
import base64
import contextvars
import hashlib
import json
import os
import re
import urllib.parse
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import cache, lru_cache, partial
from threading import Lock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, ParamSpec, TypeAlias, TypeVar, cast, get_args, overload

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import (
    AWS_SIGNING_MAX_THREADS,
    BEDROCK_EMBEDDING_PROVIDERS_LITERAL,
    BEDROCK_IAM_CACHE_FETCH_LOCK_STRIPES,
    BEDROCK_IAM_CACHE_MAX_ENTRIES,
    BEDROCK_INVOKE_PROVIDERS_LITERAL,
    BEDROCK_MAX_POLICY_SIZE,
    STS_CREDENTIAL_EXPIRY_SAFETY_MARGIN_SECONDS,
)
from litellm.litellm_core_utils.aws_partition import (
    contains_bedrock_arn,
    get_aws_dns_suffix,
    get_bedrock_arn_region,
    get_bedrock_host_region,
)
from litellm.litellm_core_utils.dd_tracing import tracer
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.llms.bedrock.session_identity import (
    resolve_bedrock_session_identity,
    warn_identity_tags_not_applied,
    warn_session_tags_without_role,
)
from litellm.llms.bedrock.web_identity_session_policy import (
    BEDROCK_SESSION_POLICY,
    WebIdentitySessionPolicy,
    session_policy_document,
)
from litellm.secret_managers.main import get_secret, get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.bedrock import AWS_AUTH_PARAM_KEYS, AwsAuthParams, AwsSessionTag, BearerPreparedRequest

if TYPE_CHECKING:
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSPreparedRequest
    from botocore.credentials import Credentials
    from types_boto3_sts.type_defs import AssumeRoleResponseTypeDef
else:
    Credentials = Any
    AWSPreparedRequest = Any


# Real AWS region names are lowercase letters, digits, and hyphens
# (e.g. "us-east-1", "eu-west-2", "us-gov-west-1", "cn-north-1").
_VALID_AWS_REGION_PATTERN: Final = re.compile(r"\A[a-z0-9-]+\Z")

# Regional STS hostnames, e.g. sts.eu-west-1.amazonaws.com or
# vpce-xxx.sts.eu-west-1.vpce.amazonaws.com
_STS_REGION_FROM_ENDPOINT_PATTERN: Final = re.compile(
    r"(?:^|\.)sts(?:-fips)?\.([a-z0-9-]+)\.(?:amazonaws\.com(?:\.cn)?|vpce\.amazonaws\.com)"
)

SIGV4_COMPUTED_HEADERS: Final = frozenset({"authorization", "x-amz-date", "x-amz-security-token", "date"})

_LONG_TERM_ACCESS_KEY_ID_PREFIX: Final = "AKIA"

_AWS_SESSION_TAGS_ADAPTER: Final[TypeAdapter[tuple[AwsSessionTag, ...]]] = TypeAdapter(tuple[AwsSessionTag, ...])
_AWS_REQUEST_PARAMS: Final = TypeAdapter(Mapping[str, object])


_RegionConfigFile: TypeAlias = tuple[str, tuple[int, int, int, int, int] | None]


def _region_config_file(path: str) -> _RegionConfigFile:
    expanded: Final = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
    try:
        stat: Final = os.stat(expanded)
    except OSError:
        return expanded, None
    return expanded, (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _boto3_default_region(
    profile: str | None,
    default_region: str | None,
    _config_file: _RegionConfigFile,
    _credentials_file: _RegionConfigFile,
) -> str | None:
    ensure_optional_import("boto3")
    import boto3

    with tracer.trace("boto3.Session()"):
        return boto3.Session(profile_name=profile, region_name=default_region).region_name


def _canonical_aws_session_tags(raw_tags: object) -> tuple[AwsSessionTag, ...] | None:
    if raw_tags is None:
        return None
    try:
        validated: Final = _AWS_SESSION_TAGS_ADAPTER.validate_python(raw_tags)
    except ValidationError as e:
        raise ValueError(
            "Invalid 'aws_session_tags' value. Expected a list of {'Key': <str>, 'Value': <str>} dicts, "
            f"e.g. [{{'Key': 'team', 'Value': 'genai'}}]. Got: {raw_tags!r}"
        ) from e
    return tuple(sorted(validated, key=lambda tag: tag["Key"]))


class _AssumeRoleParams(TypedDict):
    RoleArn: ReadOnly[str]
    RoleSessionName: ReadOnly[str]
    ExternalId: ReadOnly[NotRequired[str]]
    Tags: ReadOnly[NotRequired[tuple[AwsSessionTag, ...]]]


class _StsClientKwargs(TypedDict):
    verify: ReadOnly[bool | str]
    endpoint_url: ReadOnly[NotRequired[str]]
    region_name: ReadOnly[NotRequired[str]]


def _assume_role_params(
    aws_role_name: str,
    aws_session_name: str,
    aws_external_id: str | None,
    aws_session_tags: Sequence[AwsSessionTag] | None,
) -> _AssumeRoleParams:
    match (aws_external_id, tuple(aws_session_tags or ())):
        case (None, ()):
            return _AssumeRoleParams(RoleArn=aws_role_name, RoleSessionName=aws_session_name)
        case (None, tags):
            return _AssumeRoleParams(RoleArn=aws_role_name, RoleSessionName=aws_session_name, Tags=tags)
        case (external_id, ()):
            return _AssumeRoleParams(RoleArn=aws_role_name, RoleSessionName=aws_session_name, ExternalId=external_id)
        case (external_id, tags):
            return _AssumeRoleParams(
                RoleArn=aws_role_name, RoleSessionName=aws_session_name, ExternalId=external_id, Tags=tags
            )


def pop_aws_auth_params(
    optional_params: MutableMapping[str, object],  # mutable-ok: pops the aws_* keys out of the caller's mapping
) -> AwsAuthParams:
    return AwsAuthParams.model_validate(
        MappingProxyType({key: optional_params.pop(key, None) for key in AWS_AUTH_PARAM_KEYS})
    )


class BedrockRequestTarget(LiteLLMBaseModel):
    aws_region_name: str
    aws_bedrock_runtime_endpoint: str | None


class Boto3CredentialsInfo(BedrockRequestTarget):
    credentials: Credentials


class BearerRequestTarget(BedrockRequestTarget):
    credentials: None = None


def bedrock_bearer_token(api_key: str | None) -> str | None:
    token: Final = api_key if api_key is not None else get_secret_str("AWS_BEARER_TOKEN_BEDROCK")
    return token or None


class _WebIdentityTokenClaims(LiteLLMBaseModel):
    aud: str | list[str] | None = None
    iss: str | None = None


class AwsAuthError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url="https://us-west-2.console.aws.amazon.com/bedrock")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(self.message)  # Call the base class constructor with the parameters it needs


class SignsRequestsWithAWS:
    pass


class BaseAWSLLM(SignsRequestsWithAWS):
    # Process-wide IAM credential cache (shared across instances — Bedrock passthrough is per-request).
    # Storage is in-process memory only: no Redis backend unless attached elsewhere. Entry TTL: static
    # access-key + secret + region use ``_get_default_ttl_for_boto3_credentials`` (~59 minutes); ambient
    # env (``_auth_with_env_vars`` returns ``ttl=None``) uses ``InMemoryCache``'s ``default_ttl``
    # (600 seconds / 10 minutes); web identity STS credentials use
    # ``_get_default_ttl_for_boto3_credentials`` (~59 minutes); AssumeRole STS credentials expire with
    # the STS session itself (Expiration minus a safety margin). All are keyed on all aws_* credential
    # args plus ssl_verify, and web identity entries also on the caller class's session policy, so
    # ``aws_session_name`` scopes an entry to one attributed identity. Profiles
    # and explicit session-token tuples are not cached — see ``get_credentials`` and
    # ``_get_or_set_cached_credentials``. The bound is larger than ``InMemoryCache``'s default because
    # per-user cost attribution puts one entry per attributed identity in this cache.
    _shared_iam_cache: ClassVar[DualCache] = DualCache(
        in_memory_cache=InMemoryCache(max_size_in_memory=BEDROCK_IAM_CACHE_MAX_ENTRIES)
    )

    # Striped single-flight locks over ``_shared_iam_cache``. Concurrent misses on one credential
    # key would otherwise each issue their own STS call, which is the same thundering herd the cache
    # exists to prevent, just moved to the miss window. Striping keeps distinct identities from
    # serialising behind each other without a per-key registry that grows with the identity count.
    # A cache hit holds its stripe only for the lookup itself.
    _credential_fetch_locks: ClassVar[tuple[Lock, ...]] = tuple(
        Lock() for _ in range(BEDROCK_IAM_CACHE_FETCH_LOCK_STRIPES)
    )

    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_SESSION_POLICY
    _configured_web_identity_session_policy_document: str | None = None

    @classmethod
    @cache
    def _web_identity_session_policy_document(cls) -> str:
        return session_policy_document(cls._web_identity_session_policy)

    @property
    def _effective_web_identity_session_policy_document(self) -> str:
        return self._configured_web_identity_session_policy_document or self._web_identity_session_policy_document()

    @overload
    def __init__(self) -> None: ...

    @overload
    def __init__(
        self,
        *,
        web_identity_session_policy: WebIdentitySessionPolicy | None,
        credential_cache: DualCache | None = None,
    ) -> None: ...

    @overload
    def __init__(self, *, credential_cache: DualCache) -> None: ...

    def __init__(
        self,
        *,
        web_identity_session_policy: WebIdentitySessionPolicy | None = None,
        credential_cache: DualCache | None = None,
    ) -> None:
        self._configured_web_identity_session_policy_document = (
            None if web_identity_session_policy is None else session_policy_document(web_identity_session_policy)
        )
        self.iam_cache = credential_cache if credential_cache is not None else BaseAWSLLM._shared_iam_cache
        super().__init__()
        self.aws_authentication_params = [
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
            "aws_region_name",
            "aws_session_name",
            "aws_profile_name",
            "aws_role_name",
            "aws_web_identity_token",
            "aws_sts_endpoint",
            "aws_bedrock_runtime_endpoint",
            "aws_external_id",
            "aws_session_tags",
        ]

    def _get_ssl_verify(self, ssl_verify: bool | str | None = None) -> bool | str:
        """
        Get SSL verification setting for boto3 clients.

        This ensures that custom CA certificates are properly used for all AWS API calls,
        including STS and Bedrock services.

        Returns:
            Union[bool, str]: SSL verification setting - False to disable, True to enable,
                            or a string path to a CA bundle file
        """
        from litellm.llms.custom_httpx.http_handler import get_ssl_verify

        return get_ssl_verify(ssl_verify=ssl_verify)

    def get_cache_key(self, credential_args: Mapping[str, str | bool | tuple[AwsSessionTag, ...] | None]) -> str:
        """
        Generate a unique cache key based on the credential arguments.
        """
        # Convert credential arguments to a JSON string and hash it to create a unique key
        credential_str: Final = json.dumps(credential_args, sort_keys=True)
        return hashlib.sha256(credential_str.encode()).hexdigest()

    def _get_or_set_cached_credentials(
        self,
        credential_args: Mapping[str, str | bool | tuple[AwsSessionTag, ...] | None],
        credential_fetcher: Callable[[], tuple[Credentials, int | None]],
    ) -> Credentials:
        """
        Read-through IAM cache on the process-wide ``DualCache``.

        Only the in-memory layer is used by default (no Redis on ``_shared_iam_cache`` unless
        configured globally). TTL on write: static access-key fetches pass
        ``_get_default_ttl_for_boto3_credentials()`` (~59 minutes); ambient env passes ``ttl=None``,
        which ``InMemoryCache.set_cache`` resolves to ``default_ttl`` (600 seconds / 10 minutes by
        default).

        Used for static access-key credentials, ambient credentials from
        ``_auth_with_env_vars`` (including when skipping AssumeRole because the runtime identity
        already matches ``aws_role_name``), web identity STS credentials (plain
        non-refreshable ``Credentials`` cached ~59 min, inside the 3600s STS session), and AssumeRole
        STS credentials (cached for the lifetime of the STS session minus a safety margin).

        Profiles and explicit session-token tuples are not cached here — shared ``Credentials`` /
        refresh state must not span logical sessions.
        """
        cache_key: Final = self.get_cache_key(credential_args)
        with self._credential_fetch_locks[hash(cache_key) % len(self._credential_fetch_locks)]:
            _cached: Final = self.iam_cache.get_cache(cache_key)
            if _cached:
                return _cached
            credentials, ttl = credential_fetcher()
            self.iam_cache.set_cache(cache_key, credentials, ttl=ttl)
            return credentials

    @staticmethod
    def _is_auth_with_web_identity_token(
        aws_web_identity_token: str | None,
        aws_role_name: str | None,
        aws_session_name: str | None,
    ) -> bool:
        return aws_web_identity_token is not None and aws_role_name is not None and aws_session_name is not None

    @staticmethod
    def _is_auth_with_aws_role(aws_role_name: str | None) -> bool:
        return aws_role_name is not None

    @staticmethod
    def _is_auth_with_aws_profile(aws_profile_name: str | None) -> bool:
        return aws_profile_name is not None

    @staticmethod
    def _is_auth_with_aws_session_token_tuple(
        aws_access_key_id: str | None,
        aws_secret_access_key: str | None,
        aws_session_token: str | None,
    ) -> bool:
        return aws_access_key_id is not None and aws_secret_access_key is not None and aws_session_token is not None

    @staticmethod
    def _is_auth_with_access_key_and_secret_key(
        aws_access_key_id: str | None,
        aws_secret_access_key: str | None,
        aws_region_name: str | None,
    ) -> bool:
        return aws_access_key_id is not None and aws_secret_access_key is not None and aws_region_name is not None

    @staticmethod
    def _env_session_token_for_key_pair(aws_access_key_id: str | None, aws_secret_access_key: str | None) -> str | None:
        if aws_access_key_id and aws_access_key_id.startswith(_LONG_TERM_ACCESS_KEY_ID_PREFIX):
            return None
        env_access_key_id: Final = os.getenv("AWS_ACCESS_KEY_ID")
        if not env_access_key_id:
            return os.getenv("AWS_SESSION_TOKEN")
        env_secret_access_key: Final = os.getenv("AWS_SECRET_ACCESS_KEY")
        if aws_access_key_id != env_access_key_id or (
            env_secret_access_key and aws_secret_access_key != env_secret_access_key
        ):
            return None
        return os.getenv("AWS_SESSION_TOKEN")

    @tracer.wrap()
    def get_credentials(
        self,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        aws_region_name: str | None = None,
        aws_session_name: str | None = None,
        aws_profile_name: str | None = None,
        aws_role_name: str | None = None,
        aws_web_identity_token: str | None = None,
        aws_sts_endpoint: str | None = None,
        aws_external_id: str | None = None,
        aws_session_tags: Sequence[AwsSessionTag] | None = None,
        ssl_verify: bool | str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ):
        """
        Return a boto3.Credentials object
        """
        # Only config-sourced credentials are expanded against the environment.
        # os.environ/<VAR> references in the model config are resolved at load time,
        # so any reference still present at this point is caller-supplied input and is
        # left as-is rather than expanded into a process environment variable. Each
        # unset param falls back to its matching fixed AWS_* ambient env var, except the
        # session token, which belongs to the env key pair when one is set and is then
        # only used beside it.
        (
            aws_access_key_id,
            aws_secret_access_key,
            aws_region_name,
            aws_session_name,
            aws_profile_name,
            aws_role_name,
            aws_web_identity_token,
            aws_sts_endpoint,
            aws_external_id,
        ) = tuple(
            value if value is not None else os.getenv(env_var)
            for value, env_var in (
                (aws_access_key_id, "AWS_ACCESS_KEY_ID"),
                (aws_secret_access_key, "AWS_SECRET_ACCESS_KEY"),
                (aws_region_name, "AWS_REGION_NAME"),
                (aws_session_name, "AWS_SESSION_NAME"),
                (aws_profile_name, "AWS_PROFILE_NAME"),
                (aws_role_name, "AWS_ROLE_NAME"),
                (aws_web_identity_token, "AWS_WEB_IDENTITY_TOKEN"),
                (aws_sts_endpoint, "AWS_STS_ENDPOINT"),
                (aws_external_id, "AWS_EXTERNAL_ID"),
            )
        )
        session_token: Final = (
            aws_session_token
            if aws_session_token is not None
            else self._env_session_token_for_key_pair(aws_access_key_id, aws_secret_access_key)
        )
        identity_tags, identity_name = resolve_bedrock_session_identity(
            litellm_params if aws_role_name and aws_web_identity_token is None else None,
            _canonical_aws_session_tags(aws_session_tags),
            aws_session_name,
        )
        require_session_attribution: Final = aws_session_name is None and identity_name is not None
        session_tags: Final = _canonical_aws_session_tags(identity_tags)

        verbose_logger.debug(
            "in get credentials\n"
            "aws_access_key_id=[set=%s]\n"
            "aws_secret_access_key=[set=%s]\n"
            "aws_session_token=[set=%s]\n"
            "aws_region_name=%s\n"
            "aws_session_name=%s\n"
            "aws_profile_name=%s\n"
            "aws_role_name=%s\n"
            "aws_web_identity_token=[set=%s]\n"
            "aws_sts_endpoint=%s\n"
            "aws_external_id=%s\n"
            "aws_session_tags=%s",
            aws_access_key_id is not None,
            aws_secret_access_key is not None,
            session_token is not None,
            aws_region_name,
            identity_name,
            aws_profile_name,
            aws_role_name,
            aws_web_identity_token is not None,
            aws_sts_endpoint,
            aws_external_id,
            session_tags,
        )

        args: Final = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "aws_session_token": session_token,
            "aws_region_name": aws_region_name,
            "aws_session_name": identity_name,
            "aws_profile_name": aws_profile_name,
            "aws_role_name": aws_role_name,
            "aws_web_identity_token": aws_web_identity_token,
            "aws_sts_endpoint": aws_sts_endpoint,
            "aws_external_id": aws_external_id,
            "aws_session_tags": session_tags,
            "ssl_verify": ssl_verify,
            "require_session_attribution": require_session_attribution,
        }

        #########################################################
        # Handle diff boto3 auth flows
        # for each helper
        # Return:
        #   Credentials - boto3.Credentials
        #   cache ttl - Optional[int]. If None, the credentials are not cached. Some auth flows have no expiry time.
        #
        # iam_cache: static keys, ambient env (including skip-AssumeRole path), web identity, and
        # AssumeRole. Do not cache profile / explicit session-token paths here.
        #########################################################
        ensure_optional_import("botocore")
        if litellm_params is not None and aws_role_name and aws_web_identity_token is not None:
            warn_identity_tags_not_applied(aws_role_name)
        if session_tags and aws_role_name is None:
            warn_session_tags_without_role(tuple(tag["Key"] for tag in session_tags))
        if self._is_auth_with_web_identity_token(
            aws_web_identity_token,
            aws_role_name,
            identity_name,
        ):
            return self._get_or_set_cached_credentials(
                {**args, "web_identity_session_policy": self._effective_web_identity_session_policy_document},
                lambda: self._auth_with_web_identity_token(
                    aws_web_identity_token=cast(str, aws_web_identity_token),
                    aws_role_name=cast(str, aws_role_name),
                    aws_session_name=cast(str, identity_name),
                    aws_region_name=aws_region_name,
                    aws_sts_endpoint=aws_sts_endpoint,
                    aws_external_id=aws_external_id,
                    aws_session_tags=session_tags,
                    ssl_verify=ssl_verify,
                ),
            )
        elif self._is_auth_with_aws_role(aws_role_name):
            return self._get_or_set_cached_credentials(
                args,
                lambda: self._resolve_role_credentials(
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                    aws_session_token=session_token,
                    aws_role_name=cast(str, aws_role_name),
                    aws_session_name=identity_name,
                    aws_region_name=aws_region_name,
                    aws_sts_endpoint=aws_sts_endpoint,
                    aws_external_id=aws_external_id,
                    aws_session_tags=session_tags,
                    ssl_verify=ssl_verify,
                    require_session_attribution=require_session_attribution,
                ),
            )

        elif self._is_auth_with_aws_profile(aws_profile_name):
            credentials, _cache_ttl = self._auth_with_aws_profile(cast(str, aws_profile_name))
            return credentials
        elif self._is_auth_with_aws_session_token_tuple(
            aws_access_key_id,
            aws_secret_access_key,
            aws_session_token if aws_session_token is not None else os.getenv("AWS_SESSION_TOKEN"),
        ):
            credentials, _cache_ttl = self._auth_with_aws_session_token(
                aws_access_key_id=cast(str, aws_access_key_id),
                aws_secret_access_key=cast(str, aws_secret_access_key),
                aws_session_token=session_token,
            )
            return credentials
        elif self._is_auth_with_access_key_and_secret_key(
            aws_access_key_id,
            aws_secret_access_key,
            aws_region_name,
        ):
            return self._get_or_set_cached_credentials(
                args,
                lambda: self._auth_with_access_key_and_secret_key(
                    aws_access_key_id=cast(str, aws_access_key_id),
                    aws_secret_access_key=cast(str, aws_secret_access_key),
                    aws_region_name=cast(str, aws_region_name),
                ),
            )
        else:
            return self._get_or_set_cached_credentials(args, self._auth_with_env_vars)

    def resolve_credentials(
        self,
        auth_params: AwsAuthParams,
        aws_region_name: str | None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> Credentials:
        return self.get_credentials(
            aws_access_key_id=auth_params.aws_access_key_id,
            aws_secret_access_key=auth_params.aws_secret_access_key,
            aws_session_token=auth_params.aws_session_token,
            aws_region_name=aws_region_name,
            aws_session_name=auth_params.aws_session_name,
            aws_profile_name=auth_params.aws_profile_name,
            aws_role_name=auth_params.aws_role_name,
            aws_web_identity_token=auth_params.aws_web_identity_token,
            aws_sts_endpoint=auth_params.aws_sts_endpoint,
            aws_external_id=auth_params.aws_external_id,
            aws_session_tags=_canonical_aws_session_tags(auth_params.aws_session_tags),
            litellm_params=litellm_params,
        )

    def resolve_s3_credentials(self, params: Mapping[str, object], aws_region_name: str | None) -> Credentials:
        """S3 signing identity: the s3_* static pair as-is when both are set, otherwise the resolved aws_* params."""
        from botocore.credentials import Credentials

        from litellm.llms.bedrock.common_utils import s3_static_key_pair

        s3_pair: Final = s3_static_key_pair(params)
        if s3_pair is None:
            return self.resolve_credentials(AwsAuthParams.model_validate(params), aws_region_name, params)
        return Credentials(access_key=s3_pair[0], secret_key=s3_pair[1])

    def _get_aws_region_from_model_arn(self, model: str | None) -> str | None:
        try:
            # First check if the string contains the expected prefix
            if not isinstance(model, str) or not contains_bedrock_arn(model):
                return None

            # Split the ARN and check if we have enough parts
            parts: Final = model.split(":")
            if len(parts) < 4:
                return None

            # Get the region from the correct position
            region: Final = parts[3]
            if not region:  # Check if region is empty
                return None

            if not _VALID_AWS_REGION_PATTERN.match(region):
                return None

            return region
        except Exception:
            # Catch any unexpected errors and return None
            return None

    @staticmethod
    def _get_provider_from_model_path(
        model_path: str,
    ) -> BEDROCK_INVOKE_PROVIDERS_LITERAL | None:
        """
        Helper function to get the provider from a model path with format: provider/model-name

        Args:
            model_path (str): The model path (e.g., 'llama/arn:aws:bedrock:us-east-1:086734376398:imported-model/r4c4kewx2s0n' or 'anthropic/model-name')

        Returns:
            Optional[str]: The provider name, or None if no valid provider found
        """
        parts: Final = model_path.split("/")
        if len(parts) >= 1:
            provider: Final = parts[0]
            if provider in get_args(BEDROCK_INVOKE_PROVIDERS_LITERAL):
                return cast(BEDROCK_INVOKE_PROVIDERS_LITERAL, provider)
        return None

    @staticmethod
    def get_bedrock_invoke_provider(
        model: str,
    ) -> BEDROCK_INVOKE_PROVIDERS_LITERAL | None:
        """
        Helper function to get the bedrock provider from the model

        handles 3 scenarions:
        1. model=invoke/anthropic.claude-3-5-sonnet-20240620-v1:0 -> Returns `anthropic`
        2. model=anthropic.claude-3-5-sonnet-20240620-v1:0 -> Returns `anthropic`
        3. model=llama/arn:aws:bedrock:us-east-1:086734376398:imported-model/r4c4kewx2s0n -> Returns `llama`
        4. model=us.amazon.nova-pro-v1:0 -> Returns `nova`
        """
        if model.startswith("invoke/"):
            model = model.replace("invoke/", "", 1)

        # Special case: Check for "nova" in model name first (before "amazon")
        # This handles amazon.nova-* models which would otherwise match "amazon" (Titan)
        if "nova" in model.lower():
            if "nova" in get_args(BEDROCK_INVOKE_PROVIDERS_LITERAL):
                return cast(BEDROCK_INVOKE_PROVIDERS_LITERAL, "nova")

        _split_model: Final = model.split(".")[0]
        if _split_model in get_args(BEDROCK_INVOKE_PROVIDERS_LITERAL):
            return cast(BEDROCK_INVOKE_PROVIDERS_LITERAL, _split_model)

        # If not a known provider, check for pattern with two slashes
        provider = BaseAWSLLM._get_provider_from_model_path(model)
        if provider is not None:
            return provider

        invoke_providers: Final[tuple[BEDROCK_INVOKE_PROVIDERS_LITERAL, ...]] = get_args(
            BEDROCK_INVOKE_PROVIDERS_LITERAL
        )
        for provider in invoke_providers:
            if provider in model:
                return provider
        return None

    @staticmethod
    def get_bedrock_model_id(
        optional_params: dict[str, object],
        provider: BEDROCK_INVOKE_PROVIDERS_LITERAL | None,
        model: str,
    ) -> str:
        model_id_param: Final = optional_params.pop("model_id", None)
        if model_id_param is not None:
            model_id = BaseAWSLLM.encode_model_id(model_id=str(model_id_param))
        else:
            model_id = model
            # Strip LiteLLM routing prefixes (e.g. "bedrock/", "invoke/",
            # "bedrock/invoke/", "bedrock/converse/") that are not part of the
            # actual Bedrock model ID.  The converse path already does this; the
            # invoke path must do the same so that ARN models such as
            #   bedrock/arn:aws:bedrock:…:inference-profile/global.anthropic.…
            # are not forwarded verbatim to the Bedrock API, which would produce
            # a malformed URL and cause botocore's EventStreamBuffer to receive
            # a JSON error body instead of a binary event-stream — surfaced as a
            # misleading ChecksumMismatch (0x223a7b22 == ':{"').
            # Use split_bedrock_region_path (no break) so compound prefixes
            # like "bedrock/invoke/arn:..." are fully stripped in one call.
            from litellm.llms.bedrock.common_utils import split_bedrock_region_path

            model_id = split_bedrock_region_path(model_id)[1]
            # URL-encode ARNs so colons and slashes are safe in the URL path.
            if model_id.startswith("arn:"):
                model_id = BaseAWSLLM.encode_model_id(model_id=model_id)
                return model_id

        model_id = model_id.replace("invoke/", "", 1)
        if provider == "llama" and "llama/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="llama")
        elif provider == "deepseek_r1" and "deepseek_r1/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="deepseek_r1")
        elif provider == "openai" and "openai/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="openai")
        elif provider == "qwen2" and "qwen2/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="qwen2")
        elif provider == "qwen3" and "qwen3/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="qwen3")
        elif provider == "stability" and "stability/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="stability")
        elif provider == "moonshot" and "moonshot/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="moonshot")
        elif "nova-2/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="nova-2")
        elif "nova/" in model_id:
            model_id = BaseAWSLLM._get_model_id_from_model_with_spec(model_id, spec="nova")
        return model_id

    @staticmethod
    def _get_model_id_from_model_with_spec(
        model: str,
        spec: str,
    ) -> str:
        """
        Remove `llama` from modelID since `llama` is simply a spec to follow for custom bedrock models
        """
        model_id: Final = model.replace(spec + "/", "")
        return BaseAWSLLM.encode_model_id(model_id=model_id)

    @staticmethod
    def encode_model_id(model_id: str) -> str:
        """
        Double encode the model ID to ensure it matches the expected double-encoded format.
        Args:
            model_id (str): The model ID to encode.
        Returns:
            str: The double-encoded model ID.
        """
        return urllib.parse.quote(model_id, safe="")

    @staticmethod
    def get_bedrock_embedding_provider(
        model: str,
    ) -> BEDROCK_EMBEDDING_PROVIDERS_LITERAL | None:
        """
        Helper function to get the bedrock embedding provider from the model

        Handles scenarios like:
        1. model=cohere.embed-english-v3:0 -> Returns `cohere`
        2. model=amazon.titan-embed-text-v1 -> Returns `amazon`
        3. model=amazon.nova-2-multimodal-embeddings-v1:0 -> Returns `nova`
        4. model=us.twelvelabs.marengo-embed-2-7-v1:0 -> Returns `twelvelabs`
        5. model=twelvelabs.marengo-embed-2-7-v1:0 -> Returns `twelvelabs`
        """
        # Special case: Check for "nova" in model name first (before "amazon")
        # This handles amazon.nova-* models
        if "nova" in model.lower():
            if "nova" in get_args(BEDROCK_EMBEDDING_PROVIDERS_LITERAL):
                return cast(BEDROCK_EMBEDDING_PROVIDERS_LITERAL, "nova")

        # Handle regional models like us.twelvelabs.marengo-embed-2-7-v1:0
        if "." in model:
            parts: Final = model.split(".")
            # Check if the second part (after potential region) is a known provider
            if len(parts) >= 2:
                potential_provider = parts[1]  # e.g., "twelvelabs" from "us.twelvelabs.marengo-embed-2-7-v1:0"
                if potential_provider in get_args(BEDROCK_EMBEDDING_PROVIDERS_LITERAL):
                    return cast(BEDROCK_EMBEDDING_PROVIDERS_LITERAL, potential_provider)

            # Check if the first part is a known provider (standard format)
            potential_provider = parts[0]  # e.g., "cohere" from "cohere.embed-english-v3:0"
            if potential_provider in get_args(BEDROCK_EMBEDDING_PROVIDERS_LITERAL):
                return cast(BEDROCK_EMBEDDING_PROVIDERS_LITERAL, potential_provider)

        # Fallback: check if any provider name appears in the model string
        embedding_providers: Final[tuple[BEDROCK_EMBEDDING_PROVIDERS_LITERAL, ...]] = get_args(
            BEDROCK_EMBEDDING_PROVIDERS_LITERAL
        )
        for provider in embedding_providers:
            if provider in model:
                return provider

        return None

    @staticmethod
    def _get_aws_region_from_model_path(model: str | None) -> str | None:
        if model is None:
            return None
        from litellm.llms.bedrock.common_utils import split_bedrock_region_path

        return split_bedrock_region_path(model)[0]

    @staticmethod
    def _get_unpinned_model_id_region(optional_params: Mapping[str, object]) -> str | None:
        model_id: Final = optional_params.get("model_id")
        if optional_params.get("aws_region_name") is not None or not isinstance(model_id, str):
            return None
        return get_bedrock_arn_region(model_id)

    def _get_aws_region_name(
        self,
        optional_params: dict,
        model: str | None = None,
        model_id: str | None = None,
    ) -> str:
        """
        Get the AWS region name from the environment variables.

        Parameters:
            optional_params (dict): Optional parameters for the model call
            model (str): The model name
            model_id (str): The model ID. This is the ARN of the model, if passed in as a separate param.

        Returns:
            str: The AWS region name
        """
        aws_region_name = optional_params.get("aws_region_name", None)
        self._validate_aws_region_name(aws_region_name)
        ### SET REGION NAME ###
        if aws_region_name is None:
            # check model arn #
            if model_id is not None:
                aws_region_name = self._get_aws_region_from_model_arn(model_id)
            else:
                aws_region_name = self._get_aws_region_from_model_arn(model) or self._get_aws_region_from_model_path(
                    model
                )
            # check env #
            litellm_aws_region_name: Final = get_secret("AWS_REGION_NAME", None)

            if (
                aws_region_name is None
                and litellm_aws_region_name is not None
                and isinstance(litellm_aws_region_name, str)
            ):
                aws_region_name = litellm_aws_region_name

            standard_aws_region_name: Final = get_secret("AWS_REGION", None)
            if (
                aws_region_name is None
                and standard_aws_region_name is not None
                and isinstance(standard_aws_region_name, str)
            ):
                aws_region_name = standard_aws_region_name
        if aws_region_name is None:
            try:
                configured_region: Final = _boto3_default_region(
                    os.getenv("AWS_DEFAULT_PROFILE", os.getenv("AWS_PROFILE")),
                    os.getenv("AWS_DEFAULT_REGION"),
                    _region_config_file(os.getenv("AWS_CONFIG_FILE", "~/.aws/config")),
                    _region_config_file(os.getenv("AWS_SHARED_CREDENTIALS_FILE", "~/.aws/credentials")),
                )
                if configured_region:
                    aws_region_name = configured_region
                else:
                    aws_region_name = "us-west-2"
            except Exception:
                aws_region_name = "us-west-2"

        self._validate_aws_region_name(aws_region_name)
        return aws_region_name

    def get_aws_region_name(
        self,
        optional_params: dict[str, object],  # mutable-ok: mirrors override contract
        model: str | None = None,
        model_id: str | None = None,
    ) -> str:
        return self._get_aws_region_name(optional_params, model, model_id)

    @staticmethod
    def _validate_aws_region_name(aws_region_name: str | None) -> None:
        """
        Validate that an AWS region name conforms to the expected format
        (lowercase alphanumerics and hyphens). Raises ValueError otherwise.
        """
        if aws_region_name is None:
            return
        if not isinstance(aws_region_name, str) or not _VALID_AWS_REGION_PATTERN.match(aws_region_name):
            raise ValueError(
                f"Invalid AWS region format: {aws_region_name!r}. "
                "Region names must contain only lowercase letters, digits, and hyphens."
            )

    @classmethod
    def validate_aws_region_name(
        cls,
        aws_region_name: str | None,
    ) -> None:
        return cls._validate_aws_region_name(aws_region_name)

    @staticmethod
    def _parse_sts_region_from_endpoint(
        aws_sts_endpoint: str | None,
    ) -> str | None:
        """Extract region from sts.{region}.amazonaws.com or vpce-x.sts.{region}.vpce.amazonaws.com."""
        if not aws_sts_endpoint:
            return None
        host: Final = urllib.parse.urlparse(aws_sts_endpoint).hostname or ""
        match: Final = _STS_REGION_FROM_ENDPOINT_PATTERN.search(host)
        return match.group(1) if match else None

    @staticmethod
    def _resolve_sts_region(
        aws_sts_endpoint: str | None = None,
        aws_region_name: str | None = None,
    ) -> str | None:
        """STS signing region: parsed from aws_sts_endpoint, else AWS_REGION / AWS_DEFAULT_REGION, else the configured aws_region_name."""
        return (
            BaseAWSLLM._parse_sts_region_from_endpoint(aws_sts_endpoint)
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or aws_region_name
        )

    def _build_sts_client_kwargs(
        self,
        aws_sts_endpoint: str | None = None,
        ssl_verify: bool | str | None = None,
        aws_region_name: str | None = None,
    ) -> _StsClientKwargs:
        """STS client kwargs with aligned endpoint_url and region_name (SigV4)."""
        verify: Final = self._get_ssl_verify(ssl_verify)
        match (aws_sts_endpoint, self._resolve_sts_region(aws_sts_endpoint, aws_region_name)):
            case (None, None):
                return _StsClientKwargs(verify=verify)
            case (None, region):
                return _StsClientKwargs(verify=verify, region_name=region)
            case (endpoint, None):
                return _StsClientKwargs(verify=verify, endpoint_url=endpoint)
            case (endpoint, region):
                return _StsClientKwargs(verify=verify, endpoint_url=endpoint, region_name=region)

    def get_aws_region_name_for_non_llm_api_calls(
        self,
        aws_region_name: str | None = None,
    ):
        """
        Get the AWS region name for non-llm api calls.

        LLM API calls check the model arn and end up using that as the region name.

        For non-llm api calls eg. Guardrails, Vector Stores we just need to check the dynamic param or env vars.
        """
        self._validate_aws_region_name(aws_region_name)
        if aws_region_name is None:
            # check env #
            litellm_aws_region_name: Final = get_secret("AWS_REGION_NAME", None)

            if litellm_aws_region_name is not None and isinstance(litellm_aws_region_name, str):
                aws_region_name = litellm_aws_region_name

            standard_aws_region_name: Final = get_secret("AWS_REGION", None)
            if standard_aws_region_name is not None and isinstance(standard_aws_region_name, str):
                aws_region_name = standard_aws_region_name

            if aws_region_name is None:
                aws_region_name = "us-west-2"

        self._validate_aws_region_name(aws_region_name)
        return aws_region_name

    @staticmethod
    def _parse_arn_account_and_role_name(
        arn: str,
    ) -> tuple[str, str, str] | None:
        """
        Parse an ARN and return (partition, account_id, role_name).

        Handles:
        - arn:aws:iam::123456789012:role/MyRole
        - arn:aws:iam::123456789012:role/path/to/MyRole
        - arn:aws:sts::123456789012:assumed-role/MyRole/session-name

        Returns None if the ARN cannot be parsed.
        """
        # ARN format: arn:PARTITION:SERVICE:REGION:ACCOUNT:RESOURCE
        parts: Final = arn.split(":")
        if len(parts) < 6 or parts[0] != "arn":
            return None

        partition: Final = parts[1]  # e.g. "aws", "aws-cn", "aws-us-gov"
        account_id: Final = parts[4]
        resource: Final = ":".join(parts[5:])  # rejoin in case resource contains colons

        if resource.startswith("role/"):
            # arn:aws:iam::ACCOUNT:role/[path/]ROLE_NAME
            role_name = resource.split("/")[-1]
        elif resource.startswith("assumed-role/"):
            # arn:aws:sts::ACCOUNT:assumed-role/ROLE_NAME/SESSION
            role_parts: Final = resource.split("/")
            if len(role_parts) >= 2:
                role_name = role_parts[1]
            else:
                return None
        else:
            return None

        return partition, account_id, role_name

    def _is_already_running_as_role(
        self,
        aws_role_name: str,
        ssl_verify: bool | str | None = None,
    ) -> bool:
        """
        Check if the current environment is already running as the target IAM role.

        This handles multiple AWS environments:
        - IRSA (EKS): AWS_ROLE_ARN + AWS_WEB_IDENTITY_TOKEN_FILE are set
        - ECS task roles: Uses sts:GetCallerIdentity to check current role ARN
        - EC2 instance profiles: Uses sts:GetCallerIdentity to check current role ARN

        Compares partition, account ID, and role name to avoid cross-account
        false matches.

        Returns True if the current identity matches the target role, meaning
        we can skip sts:AssumeRole and use ambient credentials directly.
        """
        target_parsed: Final = self._parse_arn_account_and_role_name(aws_role_name)
        if target_parsed is None:
            return False

        target_partition, target_account, target_role = target_parsed

        # Fast path: IRSA environment check (no API call needed)
        current_role_arn: Final = os.getenv("AWS_ROLE_ARN")
        web_identity_token_file: Final = os.getenv("AWS_WEB_IDENTITY_TOKEN_FILE")
        if current_role_arn and web_identity_token_file:
            return current_role_arn == aws_role_name

        # For ECS/EC2: call sts:GetCallerIdentity to check if already running as the role
        try:
            ensure_optional_import("boto3")
            import boto3

            with tracer.trace("boto3.client(sts).get_caller_identity"):
                sts_client: Final = boto3.client("sts", verify=self._get_ssl_verify(ssl_verify))
                identity: Final = sts_client.get_caller_identity()
                caller_arn: Final = identity.get("Arn", "")

            caller_parsed: Final = self._parse_arn_account_and_role_name(caller_arn)
            if caller_parsed is not None:
                caller_partition, caller_account, caller_role = caller_parsed
                if (
                    caller_partition == target_partition
                    and caller_account == target_account
                    and caller_role == target_role
                ):
                    verbose_logger.debug(
                        "Current identity already matches target role: %s",
                        aws_role_name,
                    )
                    return True

        except Exception as e:
            verbose_logger.debug("Could not determine current role identity: %s", str(e))

        return False

    @staticmethod
    def _unverified_web_identity_audience(oidc_token: str) -> str | None:
        """Return the public ``aud``/``iss`` claims of a web identity JWT
        without verifying its signature, so a rejected-token error can name
        the audience LiteLLM actually sent. The signature is never read, so no
        secret is exposed."""
        segments: Final = oidc_token.split(".")
        if len(segments) != 3:
            return None
        payload: Final = segments[1]
        try:
            decoded: Final = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
            claims: Final = _WebIdentityTokenClaims.model_validate_json(decoded)
        except (ValueError, ValidationError):
            return None
        if claims.aud is None and claims.iss is None:
            return None
        return f"aud={claims.aud!r}, iss={claims.iss!r}"

    @tracer.wrap()
    def _auth_with_web_identity_token(
        self,
        aws_web_identity_token: str,
        aws_role_name: str,
        aws_session_name: str,
        aws_region_name: str | None,
        aws_sts_endpoint: str | None,
        aws_external_id: str | None = None,
        aws_session_tags: Sequence[AwsSessionTag] | None = None,
        ssl_verify: bool | str | None = None,
    ) -> tuple[Credentials, int | None]:
        """
        Authenticate with AWS Web Identity Token
        """
        ensure_optional_import("boto3")
        import boto3

        verbose_logger.debug(
            "IN Web Identity Token: %s | Role Name: %s | Session Name: %s",
            aws_web_identity_token,
            aws_role_name,
            aws_session_name,
        )

        # get_secret() expands environment-variable references (an os.environ/<VAR>
        # prefix, or a bare name matching an environment variable). Config-sourced
        # references are expanded at load time, so such a reference reaching here is
        # caller-supplied input; reject it rather than expanding a process-environment
        # value for use as the token.
        if aws_web_identity_token.startswith("os.environ/") or aws_web_identity_token in os.environ:
            raise AwsAuthError(
                message="Invalid web identity token reference.",
                status_code=400,
            )

        oidc_token: Final = get_secret(aws_web_identity_token)

        if oidc_token is None:
            raise AwsAuthError(
                message="OIDC token could not be retrieved from secret manager.",
                status_code=401,
            )

        sts_client_kwargs: Final = self._build_sts_client_kwargs(
            aws_sts_endpoint=aws_sts_endpoint,
            ssl_verify=ssl_verify,
            aws_region_name=aws_region_name,
        )

        with tracer.trace("boto3.client(sts)"):
            sts_client: Final = boto3.client("sts", **sts_client_kwargs)

        # The session policy is an IAM PERMISSION CEILING — effective
        # permissions are the intersection of the role's identity policies
        # and this policy. Any action not listed here is silently denied
        # even when the IAM role grants it. So each caller class's
        # _web_identity_session_policy must list every action its routes
        # call, or they 403 on OIDC auth only (static creds + IRSA take
        # other code paths).
        # https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRoleWithWebIdentity.html
        # https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/sts/client/assume_role_with_web_identity.html
        assume_role_params: Final = {
            "RoleArn": aws_role_name,
            "RoleSessionName": aws_session_name,
            "WebIdentityToken": oidc_token,
            "DurationSeconds": 3600,
            "Policy": self._effective_web_identity_session_policy_document,
        }

        if aws_external_id:
            verbose_logger.warning(
                "Ignoring the external id (aws_external_id or AWS_EXTERNAL_ID) for web identity auth on role %s, "
                "since STS AssumeRoleWithWebIdentity takes no ExternalId. If the role's trust policy requires "
                "sts:ExternalId, this login is denied.",
                aws_role_name,
            )

        try:
            sts_response: Final = sts_client.assume_role_with_web_identity(**assume_role_params)
        except sts_client.exceptions.InvalidIdentityTokenException as e:
            audience = self._unverified_web_identity_audience(oidc_token) if isinstance(oidc_token, str) else None
            detail: Final = f" Token {audience}" if audience else ""
            raise AwsAuthError(
                status_code=401,
                message=f"AWS STS rejected the web identity token: {e}.{detail}",
            ) from e
        except sts_client.exceptions.ClientError as e:
            error: Final = e.response.get("Error", {})
            if not aws_external_id or error.get("Code") != "AccessDenied":
                raise
            raise sts_client.exceptions.ClientError(
                {
                    **e.response,
                    "Error": {
                        **error,
                        "Message": (
                            f"{error.get('Message', '').rstrip('.')}. An external id is set (aws_external_id or "
                            "AWS_EXTERNAL_ID) but is never sent, since web identity logins cannot carry one, so if "
                            "this role's trust policy requires sts:ExternalId, no web identity login can pass it."
                        ),
                    },
                },
                e.operation_name,
            ) from e

        if aws_session_tags:
            verbose_logger.warning(
                "aws_session_tags %s are not applied to role %s: STS AssumeRoleWithWebIdentity takes no Tags "
                "parameter, so these credentials carry none of them. On this login AWS reads session tags only from "
                "the web identity token's https://aws.amazon.com/tags claim, which the token issuer has to set and "
                "the role's trust policy has to allow with sts:TagSession.",
                [tag["Key"] for tag in aws_session_tags],
                aws_role_name,
            )

        iam_creds_dict: Final = {
            "aws_access_key_id": sts_response["Credentials"]["AccessKeyId"],
            "aws_secret_access_key": sts_response["Credentials"]["SecretAccessKey"],
            "aws_session_token": sts_response["Credentials"]["SessionToken"],
            "region_name": aws_region_name,
        }

        if sts_response["PackedPolicySize"] > BEDROCK_MAX_POLICY_SIZE:
            verbose_logger.warning(
                "The policy size is greater than 75%% of the allowed size, PackedPolicySize: %s",
                sts_response["PackedPolicySize"],
            )

        with tracer.trace("boto3.Session(**iam_creds_dict)"):
            session: Final = boto3.Session(**iam_creds_dict)

        iam_creds: Final = session.get_credentials()
        return iam_creds, self._get_default_ttl_for_boto3_credentials()

    def _handle_irsa_cross_account(
        self,
        irsa_role_arn: str,
        aws_role_name: str,
        aws_session_name: str,
        web_identity_token_file: str,
        aws_external_id: str | None = None,
        aws_sts_endpoint: str | None = None,
        ssl_verify: bool | str | None = None,
        aws_region_name: str | None = None,
        aws_session_tags: Sequence[AwsSessionTag] | None = None,
    ) -> "AssumeRoleResponseTypeDef":
        """Handle cross-account role assumption for IRSA."""
        ensure_optional_import("boto3")
        import boto3

        verbose_logger.debug("Cross-account role assumption detected")

        # Read the web identity token
        with open(web_identity_token_file, "r") as f:
            web_identity_token: Final = f.read().strip()

        irsa_sts_kwargs: Final = self._build_sts_client_kwargs(
            aws_sts_endpoint=aws_sts_endpoint,
            ssl_verify=ssl_verify,
            aws_region_name=aws_region_name,
        )

        # Create an STS client without credentials
        with tracer.trace("boto3.client(sts) for manual IRSA"):
            sts_client: Final = boto3.client("sts", **irsa_sts_kwargs)

        # Manually assume the IRSA role with the session name
        verbose_logger.debug("Manually assuming IRSA role %s with session %s", irsa_role_arn, aws_session_name)
        irsa_response: Final = sts_client.assume_role_with_web_identity(
            RoleArn=irsa_role_arn,
            RoleSessionName=aws_session_name,
            WebIdentityToken=web_identity_token,
        )

        # Extract the credentials from the IRSA assumption
        irsa_creds: Final = irsa_response["Credentials"]

        # Create a new STS client with the IRSA credentials
        with tracer.trace("boto3.client(sts) with manual IRSA credentials"):
            sts_client_with_creds: Final = boto3.client(
                "sts",
                aws_access_key_id=irsa_creds["AccessKeyId"],
                aws_secret_access_key=irsa_creds["SecretAccessKey"],
                aws_session_token=irsa_creds["SessionToken"],
                **irsa_sts_kwargs,
            )

        # Get current caller identity for debugging
        try:
            caller_identity: Final = sts_client_with_creds.get_caller_identity()
            verbose_logger.debug(
                "Current identity after manual IRSA assumption: %s", caller_identity.get("Arn", "unknown")
            )
        except Exception as e:
            verbose_logger.debug("Failed to get caller identity: %s", e)

        # Now assume the target role
        verbose_logger.debug("Attempting to assume target role: %s with session: %s", aws_role_name, aws_session_name)
        return sts_client_with_creds.assume_role(
            **_assume_role_params(aws_role_name, aws_session_name, aws_external_id, aws_session_tags)
        )

    def _handle_irsa_same_account(
        self,
        aws_role_name: str,
        aws_session_name: str,
        aws_external_id: str | None = None,
        aws_sts_endpoint: str | None = None,
        ssl_verify: bool | str | None = None,
        aws_region_name: str | None = None,
        aws_session_tags: Sequence[AwsSessionTag] | None = None,
    ) -> "AssumeRoleResponseTypeDef":
        """Handle same-account role assumption for IRSA."""
        ensure_optional_import("boto3")
        import boto3

        irsa_sts_kwargs: Final = self._build_sts_client_kwargs(
            aws_sts_endpoint=aws_sts_endpoint,
            ssl_verify=ssl_verify,
            aws_region_name=aws_region_name,
        )

        verbose_logger.debug("Same account role assumption, using automatic IRSA")
        with tracer.trace("boto3.client(sts) with automatic IRSA"):
            sts_client: Final = boto3.client("sts", **irsa_sts_kwargs)

        # Get current caller identity for debugging
        try:
            caller_identity: Final = sts_client.get_caller_identity()
            verbose_logger.debug("Current IRSA identity: %s", caller_identity.get("Arn", "unknown"))
        except Exception as e:
            verbose_logger.debug("Failed to get caller identity: %s", e)

        # Assume the role
        verbose_logger.debug("Attempting to assume role: %s with session: %s", aws_role_name, aws_session_name)
        return sts_client.assume_role(
            **_assume_role_params(aws_role_name, aws_session_name, aws_external_id, aws_session_tags)
        )

    def _extract_credentials_and_ttl(self, sts_response: "AssumeRoleResponseTypeDef") -> tuple[Credentials, int | None]:
        """Extract credentials and TTL from STS response.

        The TTL carries the same safety margin as the non-IRSA assume path, so a cached entry is
        never handed out close enough to expiry to die mid-request.
        """
        from botocore.credentials import Credentials

        sts_credentials: Final = sts_response["Credentials"]
        credentials: Final = Credentials(
            access_key=sts_credentials["AccessKeyId"],
            secret_key=sts_credentials["SecretAccessKey"],
            token=sts_credentials["SessionToken"],
        )

        expiration_time: Final = sts_credentials["Expiration"]
        ttl: Final = int(
            (expiration_time - datetime.now(expiration_time.tzinfo)).total_seconds()
            - STS_CREDENTIAL_EXPIRY_SAFETY_MARGIN_SECONDS
        )

        return credentials, ttl

    def _resolve_role_credentials(
        self,
        aws_access_key_id: str | None,
        aws_secret_access_key: str | None,
        aws_session_token: str | None,
        aws_role_name: str,
        aws_session_name: str | None,
        aws_region_name: str | None,
        aws_sts_endpoint: str | None,
        aws_external_id: str | None,
        aws_session_tags: tuple[AwsSessionTag, ...] | None,
        ssl_verify: bool | str | None,
        require_session_attribution: bool = False,
    ) -> tuple[Credentials, int | None]:
        """
        Resolve credentials for a target role, either from the ambient identity or via sts:AssumeRole.

        Both the ``sts:GetCallerIdentity`` probe and the assume itself run here, so a cache hit on the
        caller's key skips both. ``aws_session_name`` defaults inside this fetcher rather than in
        ``get_credentials`` so the cache key stays stable when the caller does not supply one.
        """
        if not (aws_session_tags or aws_session_name) and self._is_already_running_as_role(
            aws_role_name, ssl_verify=ssl_verify
        ):
            verbose_logger.debug(
                "Already running as target role %s, using ambient credentials",
                aws_role_name,
            )
            return self._auth_with_env_vars()

        verbose_logger.debug("Using role assumption: calling _auth_with_aws_role")
        return self._auth_with_aws_role(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            aws_role_name=aws_role_name,
            aws_session_name=aws_session_name or f"litellm-session-{int(datetime.now().timestamp())}",
            aws_region_name=aws_region_name,
            aws_sts_endpoint=aws_sts_endpoint,
            aws_external_id=aws_external_id,
            aws_session_tags=aws_session_tags,
            ssl_verify=ssl_verify,
            require_session_attribution=require_session_attribution,
        )

    @staticmethod
    def _self_assume_was_refused(error: Exception) -> bool:
        """Whether STS refused the assume itself: a trust policy denial, or a session name or other input it rejects."""
        from botocore.exceptions import ParamValidationError

        return isinstance(error, ParamValidationError) or any(
            code in str(error) for code in ("AccessDenied", "ValidationError")
        )

    def _ambient_credentials_after_denied_self_assume(
        self, aws_role_name: str, error: str
    ) -> tuple[Credentials, int | None]:
        verbose_logger.warning(
            "AssumeRole failed for %s (%s). Caller is already running as this role; falling back to ambient credentials.",
            aws_role_name,
            error,
        )
        return self._auth_with_env_vars()

    @tracer.wrap()
    def _auth_with_aws_role(
        self,
        aws_access_key_id: str | None,
        aws_secret_access_key: str | None,
        aws_session_token: str | None,
        aws_role_name: str,
        aws_session_name: str,
        aws_region_name: str | None = None,
        aws_sts_endpoint: str | None = None,
        aws_external_id: str | None = None,
        ssl_verify: bool | str | None = None,
        aws_session_tags: Sequence[AwsSessionTag] | None = None,
        require_session_attribution: bool = False,
    ) -> tuple[Credentials, int | None]:
        """
        Authenticate with AWS Role
        """
        ensure_optional_import("boto3")
        import boto3
        from botocore.credentials import Credentials

        # Check if we're in an EKS/IRSA environment
        web_identity_token_file: Final = os.getenv("AWS_WEB_IDENTITY_TOKEN_FILE")
        irsa_role_arn: Final = os.getenv("AWS_ROLE_ARN")

        # If we have IRSA environment variables and no explicit credentials,
        # we need to use the web identity token flow
        if web_identity_token_file and irsa_role_arn and aws_access_key_id is None and aws_secret_access_key is None:
            # For cross-account role assumption with specific session names,
            # we need to manually assume the IRSA role first with the correct session name
            verbose_logger.debug("IRSA detected: using web identity token from %s", web_identity_token_file)

            try:
                # Check if we need to do cross-account role assumption
                if aws_role_name != irsa_role_arn:
                    sts_response = self._handle_irsa_cross_account(
                        irsa_role_arn,
                        aws_role_name,
                        aws_session_name,
                        web_identity_token_file,
                        aws_external_id,
                        aws_sts_endpoint=aws_sts_endpoint,
                        ssl_verify=ssl_verify,
                        aws_region_name=aws_region_name,
                        aws_session_tags=aws_session_tags,
                    )
                else:
                    sts_response = self._handle_irsa_same_account(
                        aws_role_name,
                        aws_session_name,
                        aws_external_id,
                        aws_sts_endpoint=aws_sts_endpoint,
                        ssl_verify=ssl_verify,
                        aws_region_name=aws_region_name,
                        aws_session_tags=aws_session_tags,
                    )

                return self._extract_credentials_and_ttl(sts_response)

            except Exception as e:
                verbose_logger.debug("Failed to assume role via IRSA: %s", e)
                if (
                    aws_role_name == irsa_role_arn
                    and self._self_assume_was_refused(e)
                    and not (aws_session_tags or require_session_attribution)
                ):
                    return self._ambient_credentials_after_denied_self_assume(aws_role_name, str(e))
                if "AccessDenied" in str(e) and "is not authorized to perform: sts:AssumeRole" in str(e):
                    # Provide a more helpful error message for trust policy issues
                    verbose_logger.error(
                        "Access denied when trying to assume role %s. Please ensure the trust policy of %s allows the current role to assume it. Current identity: check logs with verbose mode.",
                        aws_role_name,
                        aws_role_name,
                    )
                # Re-raise the exception instead of falling through
                raise

        # In EKS/IRSA environments, use ambient credentials (no explicit keys needed)
        # This allows the web identity token to work automatically
        sts_client_kwargs: Final = self._build_sts_client_kwargs(
            aws_sts_endpoint=aws_sts_endpoint,
            ssl_verify=ssl_verify,
            aws_region_name=aws_region_name,
        )
        if aws_access_key_id is None and aws_secret_access_key is None:
            with tracer.trace("boto3.client(sts)"):
                sts_client = boto3.client("sts", **sts_client_kwargs)
        else:
            with tracer.trace("boto3.client(sts)"):
                sts_client = boto3.client(
                    "sts",
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                    aws_session_token=aws_session_token,
                    **sts_client_kwargs,
                )

        assume_role_params: Final = _assume_role_params(
            aws_role_name, aws_session_name, aws_external_id, aws_session_tags
        )

        try:
            sts_response = sts_client.assume_role(**assume_role_params)
        except Exception as e:
            error_str: Final = str(e)
            if self._self_assume_was_refused(e):
                # Only fall back to ambient credentials if we can positively
                # confirm the caller is already the target role (same account,
                # partition, and role name).  This avoids silently using the
                # wrong identity when there is a genuine trust-policy or
                # permission misconfiguration.
                if not (aws_session_tags or require_session_attribution) and self._is_already_running_as_role(
                    aws_role_name, ssl_verify=ssl_verify
                ):
                    return self._ambient_credentials_after_denied_self_assume(aws_role_name, error_str)
                # Genuine permission error — re-raise
                verbose_logger.error(
                    "AssumeRole was refused for %s and caller is NOT the same role. Re-raising. Error: %s",
                    aws_role_name,
                    error_str,
                )
            raise

        # Extract the credentials from the response and convert to Session Credentials
        sts_credentials: Final = sts_response["Credentials"]
        credentials: Final = Credentials(
            access_key=sts_credentials["AccessKeyId"],
            secret_key=sts_credentials["SecretAccessKey"],
            token=sts_credentials["SessionToken"],
        )

        sts_expiry: Final = sts_credentials["Expiration"]
        # Convert to timezone-aware datetime for comparison
        current_time: Final = datetime.now(sts_expiry.tzinfo)
        sts_ttl: Final = (sts_expiry - current_time).total_seconds() - STS_CREDENTIAL_EXPIRY_SAFETY_MARGIN_SECONDS
        return credentials, sts_ttl

    @tracer.wrap()
    def _auth_with_aws_profile(self, aws_profile_name: str) -> tuple[Credentials, int | None]:
        """
        Authenticate with AWS profile
        """
        ensure_optional_import("boto3")
        import boto3

        # uses auth values from AWS profile usually stored in ~/.aws/credentials
        with tracer.trace("boto3.Session(profile_name=aws_profile_name)"):
            client: Final = boto3.Session(profile_name=aws_profile_name)
            return client.get_credentials(), None

    @tracer.wrap()
    def _auth_with_aws_session_token(
        self,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        aws_session_token: str | None,
    ) -> tuple[Credentials, int | None]:
        """
        Authenticate with AWS Session Token
        """
        ### CHECK FOR AWS SESSION TOKEN ###
        from botocore.credentials import Credentials

        credentials: Final = Credentials(
            access_key=aws_access_key_id,
            secret_key=aws_secret_access_key,
            token=aws_session_token,
        )

        return credentials, None

    @tracer.wrap()
    def _auth_with_access_key_and_secret_key(
        self,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        aws_region_name: str | None,
    ) -> tuple[Credentials, int | None]:
        """
        Authenticate with AWS Access Key and Secret Key
        """
        ensure_optional_import("boto3")
        import boto3

        # Check if credentials are already in cache. These credentials have no expiry time.
        with tracer.trace(
            "boto3.Session(aws_access_key_id=aws_access_key_id, aws_secret_access_key=aws_secret_access_key, region_name=aws_region_name)"
        ):
            session: Final = boto3.Session(
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key,
                region_name=aws_region_name,
            )

        credentials: Final = session.get_credentials()
        return credentials, self._get_default_ttl_for_boto3_credentials()

    @tracer.wrap()
    def _auth_with_env_vars(self) -> tuple[Credentials, int | None]:
        """
        Authenticate with AWS Environment Variables
        """
        ensure_optional_import("boto3")
        import boto3

        with tracer.trace("boto3.Session()"):
            session: Final = boto3.Session()
            credentials: Final = session.get_credentials()
            return credentials, None

    @tracer.wrap()
    def _get_default_ttl_for_boto3_credentials(self) -> int:
        """
        Get the default TTL for boto3 credentials

        Returns `3600-60` which is 59 minutes
        """
        return 3600 - 60

    def get_runtime_endpoint(
        self,
        api_base: str | None,
        aws_bedrock_runtime_endpoint: str | None,
        aws_region_name: str,
        endpoint_type: Literal["runtime", "agent", "agentcore"] | None = "runtime",
    ) -> tuple[str, str]:
        configured_endpoint: Final = (
            aws_bedrock_runtime_endpoint if isinstance(aws_bedrock_runtime_endpoint, str) else None
        )
        runtime_endpoint: Final = configured_endpoint or get_secret_str("AWS_BEDROCK_RUNTIME_ENDPOINT")
        endpoint_url: Final = (
            api_base
            or runtime_endpoint
            or self._select_default_endpoint_url(endpoint_type=endpoint_type, aws_region_name=aws_region_name)
        )
        return endpoint_url, runtime_endpoint or endpoint_url

    def _select_default_endpoint_url(
        self,
        endpoint_type: Literal["runtime", "agent", "agentcore"] | None,
        aws_region_name: str,
    ) -> str:
        """
        Select the default endpoint url based on the endpoint type

        Default endpoint url is https://bedrock-runtime.{aws_region_name}.{partition dns suffix}
        """
        dns_suffix: Final = get_aws_dns_suffix(aws_region_name)
        if endpoint_type == "agent":
            return f"https://bedrock-agent-runtime.{aws_region_name}.{dns_suffix}"
        elif endpoint_type == "agentcore":
            return f"https://bedrock-agentcore.{aws_region_name}.{dns_suffix}"
        else:
            return f"https://bedrock-runtime.{aws_region_name}.{dns_suffix}"

    @overload
    def _get_boto_credentials_from_optional_params(
        self,
        optional_params: dict,  # mutable-ok: the implementation pops the aws_* keys out of the caller's dict in place
        model: str | None = None,
        bearer_token: None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> Boto3CredentialsInfo: ...

    @overload
    def _get_boto_credentials_from_optional_params(
        self,
        optional_params: dict,  # mutable-ok: the implementation pops the aws_* keys out of the caller's dict in place
        model: str | None = None,
        *,
        bearer_token: str,
        litellm_params: Mapping[str, object] | None = None,
    ) -> BearerRequestTarget: ...

    def _get_boto_credentials_from_optional_params(
        self,
        optional_params: dict,
        model: str | None = None,
        bearer_token: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> Boto3CredentialsInfo | BearerRequestTarget:
        """
        Get boto3 credentials from optional params

        Args:
            optional_params (dict): Optional parameters for the model call

        Returns:
            Credentials: Boto3 credentials object
        """
        aws_region_name: Final = self._get_aws_region_name(optional_params, model)
        optional_params.pop("aws_region_name", None)
        auth_params: Final = pop_aws_auth_params(optional_params)
        aws_bedrock_runtime_endpoint: Final = optional_params.pop("aws_bedrock_runtime_endpoint", None)

        if bearer_token is not None:
            return BearerRequestTarget(
                aws_region_name=aws_region_name,
                aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            )

        credentials: Final[Credentials] = self.resolve_credentials(
            auth_params,
            aws_region_name,
            _AWS_REQUEST_PARAMS.validate_python(optional_params) if litellm_params is None else litellm_params,
        )
        return Boto3CredentialsInfo.model_validate(
            {
                "credentials": credentials,
                "aws_region_name": aws_region_name,
                "aws_bedrock_runtime_endpoint": aws_bedrock_runtime_endpoint,
            }
        )

    @tracer.wrap()
    def get_request_headers(
        self,
        credentials: Credentials | None,
        aws_region_name: str,
        extra_headers: dict | None,
        endpoint_url: str,
        data: str | bytes,
        headers: dict,
        api_key: str | None = None,
        supports_bearer_token: bool = True,
    ) -> AWSPreparedRequest | BearerPreparedRequest:
        aws_bearer_token: Final = bedrock_bearer_token(api_key) if supports_bearer_token else None

        if aws_bearer_token is not None:
            headers["Authorization"] = f"Bearer {aws_bearer_token}"
            bearer_request: Final = httpx.Request("POST", endpoint_url, content=data, headers=headers)
            return BearerPreparedRequest(
                method="POST",
                url=str(bearer_request.url),
                headers={
                    name.decode("ascii"): value.decode(bearer_request.headers.encoding)
                    for name, value in bearer_request.headers.raw
                },
                body=bearer_request.content,
            )
        else:
            ensure_optional_import("botocore")
            from botocore.auth import SigV4Auth
            from botocore.awsrequest import AWSRequest
            from botocore.exceptions import NoCredentialsError

            if credentials is None:
                raise NoCredentialsError()

            # Filter headers for AWS signature calculation
            # AWS SigV4 only includes specific headers in signature calculation
            aws_signature_headers: Final = self._filter_headers_for_aws_signature(headers)
            sigv4: Final = SigV4Auth(credentials, "bedrock", get_bedrock_host_region(endpoint_url) or aws_region_name)
            request = AWSRequest(
                method="POST",
                url=endpoint_url,
                data=data,
                headers=aws_signature_headers,
            )
            sigv4.add_auth(request)

            # Add back all original headers (including forwarded ones) after signature calculation
            for header_name, header_value in headers.items():
                if header_value is not None and header_name.lower() not in SIGV4_COMPUTED_HEADERS:
                    request.headers[header_name] = header_value

            if (
                extra_headers is not None
                and "Authorization" in extra_headers
                and not extra_headers["Authorization"].startswith("AWS4-HMAC-SHA256")
            ):  # prevent sigv4 from overwriting the auth header
                request.headers["Authorization"] = extra_headers["Authorization"]
        prepped: Final = request.prepare()

        return prepped

    def _filter_headers_for_aws_signature(self, headers: Mapping[str, object]) -> dict[str, object]:
        """
        Filter headers to only include those that AWS SigV4 includes in signature calculation.
        This Fixes forwarded client headers from breaking the signature calculation.
        """
        aws_signature_headers: Final = {}
        aws_headers: Final = {
            "host",
            "content-type",
            "date",
            "x-amz-date",
            "x-amz-security-token",
            "x-amz-content-sha256",
            "x-amz-algorithm",
            "x-amz-credential",
            "x-amz-signedheaders",
            "x-amz-signature",
        }

        for header_name, header_value in headers.items():
            if header_value is None:
                continue
            header_lower = header_name.lower()
            if header_lower in aws_headers or header_lower.startswith("x-amz-") or header_lower.startswith("x-amzn-"):
                aws_signature_headers[header_name] = header_value

        return aws_signature_headers

    def _sign_request(
        self,
        service_name: Literal[
            "bedrock",
            "sagemaker",
            "bedrock-agentcore",
            "s3vectors",
            "aws-external-anthropic",
        ],
        headers: dict,
        optional_params: dict[str, object],
        request_data: dict,
        api_base: str,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
        api_key: str | None = None,
    ) -> tuple[dict, bytes | None]:
        """
        Sign a request for Bedrock or Sagemaker

        Returns:
            Tuple[dict, Optional[str]]: A tuple containing the headers and the json str body of the request
        """
        aws_bearer_token: Final = bedrock_bearer_token(api_key)

        if aws_bearer_token is not None:
            headers = headers or {}
            headers["Content-Type"] = "application/json"
            headers["Authorization"] = f"Bearer {aws_bearer_token}"
            return headers, json.dumps(request_data).encode()

        # If no bearer token is set, proceed with the existing SigV4 authentication
        ensure_optional_import("botocore")
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.credentials import Credentials

        auth_params: Final = AwsAuthParams.model_validate(optional_params)
        aws_region_name: Final = get_bedrock_host_region(api_base) or self._get_aws_region_name(
            optional_params=optional_params, model=model
        )
        credentials: Final[Credentials] = self.resolve_credentials(
            auth_params,
            aws_region_name,
            _AWS_REQUEST_PARAMS.validate_python(optional_params) if service_name == "bedrock" else None,
        )

        sigv4: Final = _trimming_only_ascii_whitespace(SigV4Auth)(credentials, service_name, aws_region_name)
        headers = headers or {}
        if not any(header_name.lower() == "content-type" for header_name in headers):
            headers = {"Content-Type": "application/json", **headers}

        aws_signature_headers: Final = self._filter_headers_for_aws_signature(headers)
        request: Final = AWSRequest(
            method="POST",
            url=api_base,
            data=json.dumps(request_data),
            headers=aws_signature_headers,
        )
        sigv4.add_auth(request)

        request_headers_dict: Final = dict(request.headers)
        # Add back original headers after signing. Only headers in SignedHeaders
        # are integrity-protected; forwarded headers (x-forwarded-*) must remain unsigned.
        for header_name, header_value in headers.items():
            if header_value is not None and header_name.lower() not in SIGV4_COMPUTED_HEADERS:
                request_headers_dict[header_name] = header_value
        incoming_authorization: Final = next(
            (value for name, value in headers.items() if name.lower() == "authorization" and value is not None),
            None,
        )
        if incoming_authorization is not None and not incoming_authorization.startswith(
            "AWS4-HMAC-SHA256"
        ):  # prevent sigv4 from overwriting the auth header
            request_headers_dict["Authorization"] = incoming_authorization

        return request_headers_dict, request.body


_SIGV4_HEADER_WHITESPACE: Final = re.compile(r"[\t\n\v\f\r ]+")


@cache
def _trimming_only_ascii_whitespace(signer: "type[SigV4Auth]") -> "type[SigV4Auth]":
    class AsciiWhitespaceSigV4Auth(signer):
        # AWS trims and collapses only ASCII whitespace in a signed header value, while botocore's str.split() also
        # drops U+0085 and U+00A0, the latin-1 text of bytes inside many UTF-8 letters such as "à" (c3 a0)
        def _header_value(self, value: str) -> str:
            return _SIGV4_HEADER_WHITESPACE.sub(" ", value).strip(" ")

    return AsciiWhitespaceSigV4Auth


def sign_aws_request(
    method: str,
    get_credentials: Callable[[], Credentials],
    service_name: str,
    aws_region_name: str | None,
    url: str,
    body: str | bytes,
    headers: Mapping[str, str],
) -> AWSPreparedRequest:
    ensure_optional_import("botocore")
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    aws_request: Final = AWSRequest(method=method, url=url, data=body, headers=headers)
    SigV4Auth(get_credentials(), service_name, aws_region_name).add_auth(aws_request)
    return aws_request.prepare()


def sign_aws_json_post(
    get_credentials: Callable[[], Credentials],
    service_name: str,
    aws_region_name: str | None,
    url: str,
    body: str,
    headers: Mapping[str, str],
) -> AWSPreparedRequest:
    return sign_aws_request("POST", get_credentials, service_name, aws_region_name, url, body, headers)


_SignParams = ParamSpec("_SignParams")
_SignedRequest = TypeVar("_SignedRequest")

AWS_SIGNING_EXECUTOR: Final = ThreadPoolExecutor(max_workers=AWS_SIGNING_MAX_THREADS, thread_name_prefix="aws-signing")


async def run_aws_signing(
    sign: Callable[_SignParams, _SignedRequest],
    /,
    *args: _SignParams.args,
    **kwargs: _SignParams.kwargs,  # kwargs-ok: ParamSpec forwarding keeps the wrapped signing signature
) -> _SignedRequest:
    context: Final = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        AWS_SIGNING_EXECUTOR, partial(context.run, sign, *args, **kwargs)
    )


async def run_off_loop_if_aws(
    provider_config: object,
    call: Callable[_SignParams, _SignedRequest],
    /,
    *args: _SignParams.args,
    **kwargs: _SignParams.kwargs,  # kwargs-ok: ParamSpec forwarding keeps the wrapped call's signature
) -> _SignedRequest:
    if isinstance(provider_config, SignsRequestsWithAWS):
        return await run_aws_signing(call, *args, **kwargs)
    return call(*args, **kwargs)
