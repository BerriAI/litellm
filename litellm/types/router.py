"""
litellm.Router Types - includes RouterConfig, UpdateRouterConfig, ModelInfo etc
"""

import datetime
import enum
import functools
import hashlib
import hmac
import re
import secrets
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
    get_type_hints,
)
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from openai import Timeout as SDKTimeout
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_validator,
)
from typing_extensions import Protocol, ReadOnly, Required, TypedDict, runtime_checkable

from litellm._logging import verbose_logger, verbose_router_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout
from litellm.litellm_core_utils.core_helpers import apply_best_effort_alias, normalize_drop_params
from litellm.litellm_core_utils.provider_affinity import validate_provider_affinity_header_name
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.auth.special_headers import SpecialHeaders
from litellm.types.router_weights import RouterWeights

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.router_api import RoutingContext as RouterContext

from .completion import CompletionRequest
from .embedding import EmbeddingRequest
from .litellm_params import RoutingStrategyName
from .llms.bedrock import AwsSessionTag
from .llms.openai import OpenAIFileObject
from .search import SearchProvider
from .utils import (
    # private alias: `from .types.router import *` would rebind a public Final in litellm/__init__.py
    API_KEY_SECRET_REFERENCE_REJECTION as _API_KEY_SECRET_REFERENCE_REJECTION,
)
from .utils import (
    OIDC_SECRET_REFERENCE_PREFIX as _OIDC_SECRET_REFERENCE_PREFIX,
)
from .utils import (
    AdminApiKeySecretReference as _AdminApiKeySecretReference,
)
from .utils import (
    CooldownDeploymentInfo,
    CustomPricingLiteLLMParams,
    MirroredPricingParams,
    ModelResponse,
    StandardLoggingRoutingDecision,
)
from .utils import (
    github_copilot_oauth_litellm_params as _github_copilot_oauth_litellm_params,
)
from .utils import (
    server_owned_wif_litellm_params as _server_owned_wif_litellm_params,
)

AllowedModelRegion: TypeAlias = Literal["eu", "us"]

_OPAQUE_VALUE: Final = TypeAdapter(object)


class SilentExperimentFlag(TypedDict, total=False):
    is_silent_experiment: ReadOnly[bool]


class FallbackSkipReason(str, enum.Enum):
    NOT_AUTHORIZED = "not_authorized"
    OVER_BUDGET = "over_budget"
    RATE_LIMITED = "rate_limited"
    MODE_INCOMPATIBLE = "mode_incompatible"


@dataclass(frozen=True, slots=True)
class SkippedFallbackTarget:
    target: str
    reason: FallbackSkipReason


class ConfigurableClientsideParamsCustomAuth(TypedDict):
    api_base: str


CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS = list[str | ConfigurableClientsideParamsCustomAuth] | None


class ModelConfig(LiteLLMBaseModel):
    model_name: str
    litellm_params: CompletionRequest | EmbeddingRequest
    tpm: int
    rpm: int

    model_config = ConfigDict(protected_namespaces=())


class RoutingGroup(LiteLLMBaseModel):
    """
    A group of models that share a routing strategy.
    """

    group_name: str
    models: list[str]
    routing_strategy: str
    routing_strategy_args: dict | None = None

    model_priorities: dict[str, Annotated[int, Field(strict=True, ge=1, le=9007199254740991)]] | None = Field(
        default=None,
        description="For priority groups, every model's priority. Lower numbers are tried first; equal numbers share traffic.",
    )

    @model_validator(mode="after")
    def _validate_model_priorities(self) -> "RoutingGroup":
        if self.routing_strategy != "priority":
            if self.model_priorities:
                raise ValueError("model_priorities requires routing_strategy='priority'")
            return self
        if not self.models or len(self.models) != len(frozenset(self.models)):
            raise ValueError("Priority routing groups require nonempty, distinct models")
        if self.model_priorities is None or frozenset(self.model_priorities) != frozenset(self.models):
            raise ValueError("model_priorities must contain exactly the group's models")
        if self.routing_strategy_args:
            raise ValueError("Priority routing groups use model_priorities, not routing_strategy_args")
        return self

    model_config = ConfigDict(protected_namespaces=())


class RouterConfig(LiteLLMBaseModel):
    model_list: list[ModelConfig]

    redis_url: str | None = None
    redis_host: str | None = None
    redis_port: int | None = None
    redis_password: str | None = None

    cache_responses: bool | None = False
    cache_kwargs: dict | None = Field(default={})
    caching_groups: list[tuple[str, list[str]]] | None = None
    client_ttl: int | None = 3600
    num_retries: int | None = 0
    timeout: float | None = None
    default_litellm_params: dict[str, str] | None = Field(default={})
    set_verbose: bool | None = False
    fallbacks: list | None = Field(default=[])
    allowed_fails: int | None = None
    context_window_fallbacks: list | None = Field(default=[])
    model_group_alias: dict[str, list[str]] | None = Field(default={})
    retry_after: int | None = 0
    routing_strategy: RoutingStrategyName = "simple-shuffle"
    routing_groups: list[RoutingGroup] | None = None

    model_config = ConfigDict(protected_namespaces=())


class RetryPolicy(LiteLLMBaseModel):
    """
    Use this to set a custom number of retries per exception type
    If RateLimitErrorRetries = 3, then 3 retries will be made for RateLimitError
    Mapping of Exception type to number of retries
    https://docs.litellm.ai/docs/exception_mapping
    """

    BadRequestErrorRetries: int | None = None
    AuthenticationErrorRetries: int | None = None
    TimeoutErrorRetries: int | None = None
    RateLimitErrorRetries: int | None = None
    ContentPolicyViolationErrorRetries: int | None = None
    InternalServerErrorRetries: int | None = None
    ServiceUnavailableErrorRetries: int | None = None
    NotFoundErrorRetries: int | None = None
    DefaultRetries: int | None = None


OptionalPreCallChecks = list[
    Literal[
        "prompt_caching",
        "router_budget_limiting",
        "responses_api_deployment_check",
        "deployment_affinity",
        "session_affinity",
        "forward_client_headers_by_model_group",
        "enforce_model_rate_limits",
        "encrypted_content_affinity",
    ]
]


FallbackTargets: TypeAlias = Sequence[str | Mapping[str, JsonValue]]
ContentPolicyFallbackRule: TypeAlias = Annotated[Mapping[str, FallbackTargets], Field(min_length=1, max_length=1)]
ContentPolicyFallbackRules: TypeAlias = Sequence[ContentPolicyFallbackRule]


class UpdateRouterConfig(LiteLLMBaseModel):
    """
    Set of params that you can modify via `router.update_settings()`.
    """

    routing_strategy_args: dict | None = None
    routing_strategy: str | None = None
    routing_groups: list[RoutingGroup] | None = None
    retry_policy: RetryPolicy | None = None
    model_group_retry_policy: dict[str, RetryPolicy] | None = None
    model_group_affinity_config: dict[str, list[str]] | None = None
    allowed_fails: int | None = None
    cooldown_time: float | None = None
    num_retries: int | None = None
    timeout: float | None = None
    max_retries: int | None = None
    retry_after: float | None = None
    fallbacks: list[dict] | None = None
    context_window_fallbacks: list[dict] | None = None
    content_policy_fallbacks: ContentPolicyFallbackRules | None = None
    model_group_alias: dict[str, str | dict] | None = Field(default={})
    enable_tag_filtering: bool | None = None
    weights: RouterWeights | None = None
    tag_routing_prefix: str | None = None
    optional_pre_call_checks: OptionalPreCallChecks | None = None
    fallback_on_unsupported_params: bool | None = None
    fallback_on_saturation: bool | None = None

    model_config = ConfigDict(protected_namespaces=())


def _as_utc(value: datetime.datetime | None) -> datetime.datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


class ModelAccessWindow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    start: datetime.time
    end: datetime.time
    timezone: str
    team_ids: tuple[str, ...] = Field(min_length=1)

    @field_validator("start", "end")
    @classmethod
    def _naive_wall_clock(cls, value: datetime.time) -> datetime.time:
        if value.tzinfo is not None:
            raise ValueError("start and end must be local wall-clock times without a UTC offset")
        return value

    @field_validator("timezone")
    @classmethod
    def _known_iana_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown IANA timezone '{value}'") from exc
        return value

    @field_validator("team_ids")
    @classmethod
    def _non_empty_team_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not team_id for team_id in value):
            raise ValueError("team_ids entries must be non-empty")
        return value

    @model_validator(mode="after")
    def _start_differs_from_end(self) -> "ModelAccessWindow":
        if self.start == self.end:
            raise ValueError("start and end must differ")
        return self


def _whole_float_as_int(value: object) -> object:
    return int(value) if isinstance(value, float) and value.is_integer() else value


_WHOLE_NUMBER: Final = re.compile(r"[+-]?\d{1,19}")
_ROUTER_INT_RANGE: Final = range(-(2**63), 2**63)


def _whole_number(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and _WHOLE_NUMBER.fullmatch(value.strip()):
        return int(value.strip())
    return None


def codex_priority_value(value: object) -> int | None:
    number: Final = _whole_number(value)
    return number if number is not None and number in _ROUTER_INT_RANGE else None


@functools.lru_cache(maxsize=256)
def _warn_ignored_codex_priority(shown: str) -> None:
    verbose_router_logger.warning(
        "model_info.codex_priority %s is not a whole number the router can hold, so it is ignored", shown
    )


def _codex_priority_or_none(value: object) -> int | None:
    priority: Final = codex_priority_value(value)
    if priority is None and value is not None:
        _warn_ignored_codex_priority(repr(value)[:80])
    return priority


CodexPriority: TypeAlias = Annotated[int | None, BeforeValidator(_codex_priority_or_none)]


def _reject_bool_keepalive_timeout(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError(  # noqa: TRY004  # Pydantic BeforeValidator only converts ValueError to ValidationError
            "keepalive_timeout must be a non-negative number, not a boolean"
        )
    return value


class ModelInfo(MirroredPricingParams):
    enforce_supported_endpoints: bool | None = None
    id: str | None  # Allow id to be optional on input, but it will always be present as a str in the model instance
    db_model: bool = False  # used for proxy - to separate models which are stored in the db vs. config.
    updated_at: datetime.datetime | None = None
    updated_by: str | None = None

    created_at: datetime.datetime | None = None
    created_by: str | None = None

    base_model: str | None = None  # specify if the base model is azure/gpt-3.5-turbo etc for accurate cost tracking
    pricing_provider: str | None = None  # provider whose cost-map rows price this deployment, else custom_llm_provider
    tier: Literal["free", "paid"] | None = None

    """
    Team Model Specific Fields
    """
    # the team id that this model belongs to
    team_id: str | None = None

    # the model_name that can be used by the team when making LLM calls
    team_public_model_name: str | None = None
    member_auto_router: bool = False

    # admin-toggled pause flag; mirrors LiteLLM_ProxyModelTable.blocked
    blocked: bool | None = None
    discoverable: bool | None = None
    codex_priority: CodexPriority = None

    access_windows: tuple[ModelAccessWindow, ...] | None = None

    # Bounds live on the model rather than litellm.constants: names there reach
    # litellm/__init__ through several modules' star re-exports, and a Final rebound that
    # way trips the basedpyright gate.
    MAX_PTU_COUNT: ClassVar[int] = 1_000_000
    MAX_COST_PER_PTU_PER_HOUR: ClassVar[float] = 1_000_000.0

    ptu_count: int | None = None
    cost_per_ptu_per_hour: float | None = None
    ptu_effective_from: datetime.datetime | None = None
    ptu_effective_to: datetime.datetime | None = None
    ptu_shares: Mapping[str, Annotated[StrictInt, BeforeValidator(_whole_float_as_int)]] | None = None

    # when tag-based routing's "!" or "&" constraints eliminate every deployment
    # in this model group, fall back to the default-tagged pool instead of
    # raising no_deployments_with_tag_routing. Defaults to False (raise), so
    # existing "!" negation behavior is unchanged unless explicitly opted in.
    allow_fail_open: bool | None = None

    # per-model-group override for router_settings.enable_tag_filtering; unset
    # defers to the router-wide default. Checked against any deployment in the
    # group, so set it consistently across every deployment sharing this
    # model_name. A request-level enable_tag_filtering=True (from key/team
    # settings) still wins over this, exactly as it already does over the
    # router-wide default.
    enable_tag_filtering: bool | None = None

    # when True, calls routed to this deployment persist a router_metadata block
    # (requested model group, selected model + provider, router correlation id)
    # in the spend log row's metadata. Set it on every deployment of the group.
    internal_router_model: bool | None = None

    max_embedding_batch_size: Annotated[int, Field(gt=0)] | None = None

    batch_enqueued_token_limit: Annotated[int, Field(gt=0)] | None = None

    # deployments that set the same value share one provider encryption boundary, so encrypted reasoning
    # minted on one can be replayed to another (e.g. regional endpoints of one OpenAI organization)
    encrypted_content_boundary: Annotated[str, Field(min_length=1)] | None = None

    def __init__(self, id: str | int | None = None, **params: object) -> None:
        if id is None:
            id = str(uuid.uuid4())  # Generate a UUID if id is None or not provided
        elif isinstance(id, int):
            id = str(id)
        super().__init__(id=id, **params)

    @model_validator(mode="after")
    def _validate_ptu_bounds(self) -> "ModelInfo":
        if self.ptu_count is not None and not 0 < self.ptu_count <= self.MAX_PTU_COUNT:
            raise ValueError(f"ptu_count must be a positive integer no greater than {self.MAX_PTU_COUNT}")
        if (
            self.cost_per_ptu_per_hour is not None
            and not 0 <= self.cost_per_ptu_per_hour <= self.MAX_COST_PER_PTU_PER_HOUR
        ):
            raise ValueError(
                f"cost_per_ptu_per_hour must be a finite number between 0 and {self.MAX_COST_PER_PTU_PER_HOUR}"
            )
        start: Final = _as_utc(self.ptu_effective_from)
        end: Final = _as_utc(self.ptu_effective_to)
        if start is not None and end is not None and end <= start:
            raise ValueError("ptu_effective_to must be after ptu_effective_from")
        return self

    model_config = ConfigDict(extra="allow")

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None) -> object:
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> object:
        # Allow dictionary-style access to attributes
        return _OPAQUE_VALUE.validate_python(getattr(self, key))

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class CredentialLiteLLMParams(LiteLLMBaseModel):
    if TYPE_CHECKING:

        def __init__(self, /, **data: object) -> None: ...  # kwargs-ok: credential fields vary by provider

    api_key: _AdminApiKeySecretReference | str | None = None
    api_base: str | None = None
    api_version: str | None = None
    ## AZURE OAUTH ##
    # Without this field, ``get_deployment_credentials_with_provider``
    # round-trips ``litellm_params`` through a strict Pydantic dump and
    # silently drops the OAuth token before the files/batch/passthrough
    # callers see it, breaking Azure deployments configured with
    # ``azure_ad_token`` instead of a static ``api_key`` (#30235).
    azure_ad_token: str | None = None
    tenant_id: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    azure_scope: str | None = None
    azure_username: str | None = None
    azure_password: str | None = None
    ## VERTEX AI ##
    vertex_project: str | None = None
    vertex_location: str | None = None
    vertex_credentials: str | dict | None = None
    ## UNIFIED PROJECT/REGION ##
    region_name: str | None = None
    workspace_id: str | None = Field(default=None, coerce_numbers_to_str=True)

    ## OBJECT STORAGE (files / batches) ##
    gcs_bucket_name: str | None = None
    bucket_name: str | None = None
    allow_legacy_cloud_file_ids: bool | None = None

    ## AWS BEDROCK / SAGEMAKER ##
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    aws_region_name: str | None = None
    aws_session_name: str | None = None
    aws_profile_name: str | None = None
    aws_role_name: str | None = None
    aws_web_identity_token: str | None = None
    aws_sts_endpoint: str | None = None
    aws_external_id: str | None = None
    aws_session_tags: Sequence[AwsSessionTag] | None = None
    aws_bedrock_runtime_endpoint: str | None = None
    aws_bedrock_control_plane_endpoint: str | None = None
    aws_bedrock_control_plane_regional_fallback: bool | None = None
    aws_bedrock_project_id: str | None = None
    s3_bucket_name: str | None = None
    s3_endpoint_url: str | None = None
    s3_region_name: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_encryption_key_id: str | None = None
    s3_bucket_owner: str | None = None
    aws_batch_role_arn: str | None = None
    s3_output_bucket_name: str | None = None
    bedrock_tags: list | None = None
    ## IBM WATSONX ##
    watsonx_region_name: str | None = None

    anthropic_auth_type: Literal["api_key", "claude_subscription"] | None = None

    ## ANTHROPIC WORKLOAD IDENTITY FEDERATION ##
    # Without these, get_deployment_credentials_with_provider silently drops a
    # litellm_params-configured WIF setup before files/batches/passthrough callers see
    # it, the same #30235-shaped gap azure_ad_token above was added to close.
    anthropic_federation_rule_id: str | None = None
    anthropic_organization_id: str | None = None
    anthropic_service_account_id: str | None = None
    anthropic_federation_workspace_id: str | None = None
    anthropic_identity_token_file: str | None = None
    anthropic_identity_token: str | None = None
    anthropic_identity_source: str | None = None
    anthropic_issuer_url: str | None = None
    anthropic_issuer_subject: str | None = None
    anthropic_issuer_audience: str | None = None
    anthropic_issuer_ttl_seconds: int | None = None
    anthropic_issuer_signing_key_ref: str | None = None
    anthropic_keycloak_token_url: str | None = None
    anthropic_keycloak_client_id: str | None = None
    anthropic_keycloak_auth_method: str | None = None
    anthropic_keycloak_client_secret_ref: str | None = None
    anthropic_keycloak_scope: str | None = None
    # Server-set when a client redirects api_base. Declared so it survives the strict dump the
    # other federation fields above are declared for, rather than being rebuilt away in transit.
    anthropic_disable_workload_identity_federation: bool | None = None

    ## OPENAI WORKLOAD IDENTITY FEDERATION ##
    openai_identity_provider_id: str | None = None
    openai_service_account_id: str | None = None
    openai_identity_token_file: str | None = None
    token_exchange_endpoint: str | None = None
    token_exchange_profile: str | None = None
    token_exchange_scope: str | None = None
    token_exchange_audience: str | None = None
    github_copilot_app_id: str | int | None = None
    github_copilot_app_installation_id: str | int | None = None
    github_copilot_app_private_key_ref: str | None = None
    github_copilot_app_private_key: str | None = None


def _api_key_secret_reference(fields: Mapping[str, object]) -> tuple[str, ...]:
    """The call path reads an ``oidc/`` api_key reference from the proxy's own filesystem or environment
    and sends the result upstream, so it is server-owned the same way a federation field is."""
    api_key: Final = fields.get("api_key")
    return ("api_key",) if isinstance(api_key, str) and api_key.startswith(_OIDC_SECRET_REFERENCE_PREFIX) else ()


def holds_api_key_secret_reference(fields: Mapping[str, object]) -> bool:
    return bool(_api_key_secret_reference(fields))


def server_owned_wif_fields_present(fields: Mapping[str, object]) -> tuple[str, ...]:
    """Server-owned federation or OAuth token-exchange field names set in ``fields``, plus ``api_key``
    when it holds an ``oidc/`` secret reference.

    ``fields`` is a ``litellm_params`` dict (or a credential's ``credential_values`` mapping,
    which feeds the same resolution when referenced by name). Derived from
    ``server_owned_wif_litellm_params`` rather than hand-copied, so a persistence gate built on
    this stays correct when a server-owned field is added there.
    """
    return tuple(
        name for name in _server_owned_wif_litellm_params if fields.get(name) is not None
    ) + _api_key_secret_reference(fields)


def server_owned_wif_fields_named(keys: Container[str]) -> tuple[str, ...]:
    """Server-owned federation or OAuth token-exchange field names appearing in ``keys``, whatever
    value they carry.

    The write gates on credentials need this key-based sibling of ``server_owned_wif_fields_present``:
    ``get_litellm_params`` forwards a server-owned field on key presence, so a persisted
    ``{"anthropic_issuer_url": None}`` can wedge every deployment that references the credential
    even though no value is set. Pass a mapping (its keys are tested) or a plain collection of key
    names.
    """
    return tuple(name for name in _server_owned_wif_litellm_params if name in keys)


def server_owned_wif_fields_written(values: Mapping[str, object]) -> tuple[str, ...]:
    return server_owned_wif_fields_named(values) + _api_key_secret_reference(values)


_WIF_POINTER_FIELDS: Final = frozenset(name for name in _server_owned_wif_litellm_params if name.endswith("_ref"))


def holds_secret_pointer(param_name: str) -> bool:
    """A ``*_ref`` federation field is a secret POINTER the identity source dereferences at use
    time, so a loader expanding ``os.environ/`` values must leave it as written."""
    return param_name in _WIF_POINTER_FIELDS


_RESERVED_INIT_KEYS: Final = frozenset({"self", "params", "__class__"})

_STRICT_LITELLM_PARAMS: Final = MappingProxyType({"strict_litellm_params": True})

_StrictlyValidatedParams = TypeVar("_StrictlyValidatedParams", bound=BaseModel)


def validate_litellm_params_strictly(
    params_model: type[_StrictlyValidatedParams], params: Mapping[str, object]
) -> _StrictlyValidatedParams:
    return params_model.model_validate(params, context=_STRICT_LITELLM_PARAMS)


def _none_when_malformed_outside_strict_validation(
    value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> object:
    try:
        return _OPAQUE_VALUE.validate_python(handler(value))
    except ValidationError:
        if info.context is _STRICT_LITELLM_PARAMS:
            raise
        return None


_DAILY_RESET_TIME_PATTERN: Final = re.compile(r"\d{2}:\d{2}")


def parse_daily_reset_time(value: str | None) -> datetime.timedelta:
    """`daily_reset_time` is "HH:MM" in UTC, when the rpd/tpd window starts over; unset means midnight UTC."""
    if value is None:
        return datetime.timedelta(0)
    if _DAILY_RESET_TIME_PATTERN.fullmatch(value) is None:
        raise ValueError(f"daily_reset_time must be HH:MM in UTC, got {value!r}")
    parsed: Final = datetime.time.fromisoformat(value)
    return datetime.timedelta(hours=parsed.hour, minutes=parsed.minute)


class GenericLiteLLMParams(CredentialLiteLLMParams, CustomPricingLiteLLMParams):
    """
    LiteLLM Params without 'model' arg (used across completion / assistants api)
    """

    if TYPE_CHECKING:

        def __init__(self, /, **data: object) -> None: ...  # kwargs-ok: provider parameters vary by deployment

    custom_llm_provider: str | None = None
    oauth_client_credentials: bool | None = None
    oauth_token_url: str | None = None
    oauth_client_id: str | None = None
    oauth_client_secret: str | None = Field(default=None, repr=False)
    oauth_scope: str | None = None
    responses_api_version: str | None = None
    tpm: int | None = None
    rpm: int | None = None
    itpm: int | None = None
    otpm: int | None = None
    tpd: int | None = None
    rpd: int | None = None
    daily_reset_time: str | None = None
    tpm_counts_cached_tokens: bool | None = None
    timeout: float | str | httpx.Timeout | SDKTimeout | None = None  # if str, pass in as os.environ/
    # read timeout of a live stream, a faked stream takes the longer of this and timeout. If str, pass in as os.environ/
    stream_timeout: float | str | None = None
    # time to first model output, not counting lifecycle or keepalive frames. Router streams from completion,
    # acompletion, atext_completion, anthropic_messages, aanthropic_messages and non-background aresponses honor it.
    # Sync text_completion, sync responses, background aresponses and every other call ignore it
    stream_ttft_timeout: float | str | None = None
    keepalive_timeout: (
        Annotated[
            float,
            BeforeValidator(_reject_bool_keepalive_timeout),
            Field(ge=0, allow_inf_nan=False),
        ]
        | None
    ) = None
    # per service_tier overrides of timeout / stream_timeout, used when the request's service_tier matches a key
    timeout_by_service_tier: Mapping[str, float] | None = None
    stream_timeout_by_service_tier: Mapping[str, float] | None = None
    max_retries: int | None = None
    drop_params: bool | str | None = None
    organization: str | None = None  # for openai orgs
    configurable_clientside_auth_params: CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS = None
    litellm_credential_name: str | None = None
    provider_affinity_header: str | None = None
    check_provider_endpoint: bool | None = None

    ## LOGGING PARAMS ##
    litellm_trace_id: str | None = None

    max_file_size_mb: float | None = None

    # Proxy-wide default rate limits applied to any API key using this deployment
    # when the key does not have a model-specific tpm/rpm limit configured.
    default_api_key_tpm_limit: int | None = None
    default_api_key_rpm_limit: int | None = None

    # Deployment budgets
    max_budget: float | None = None
    budget_duration: str | None = None
    keepalive_seconds: float | None = None
    # keepalive_seconds is operator-only by default: a client's request-level
    # value is ignored unless the deployment opts in here. Prevents a client
    # from unilaterally enabling heartbeats (and the LB-idle-timeout evasion
    # that comes with them) for a deployment that never configured them.
    allow_client_keepalive_override: bool | None = False
    use_in_pass_through: bool | None = False
    use_litellm_proxy: bool | None = False
    use_chat_completions_api: bool | None = None
    use_xai_oauth: bool | None = Field(
        default=False,
        description="Use stored xAI OAuth credentials when no xAI API key is configured.",
    )
    chatgpt_auth_file: str | None = Field(
        default=None,
        description="Path to a ChatGPT OAuth auth.json for this deployment.",
    )
    fireworks_forward_user_id: bool | None = Field(
        default=None,
        description="Send the LiteLLM user id of the calling key as the `user` field on Fireworks AI chat, responses and messages requests.",
    )
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)
    merge_reasoning_content_in_choices: bool | None = False
    thought_signature_in_tool_call_id: Annotated[
        bool | None, WrapValidator(_none_when_malformed_outside_strict_validation)
    ] = None
    model_info: dict | None = None
    mock_response: str | ModelResponse | Exception | object | None = None

    # tag-based routing
    tags: list[str] | None = None
    # regex patterns matched against request headers for tag routing
    tag_regex: list[str] | None = None

    # auto-router params
    switchyard_router_config: Mapping[str, object] | None = None
    auto_router_config_path: str | None = None
    auto_router_config: str | None = None
    auto_router_default_model: str | None = None
    auto_router_embedding_model: str | None = None
    auto_router_max_input_chars: int | None = None
    # Compression policy for the two hops of a routed request. Both unset means the
    # request's own compression guardrails apply to both, as they always have.
    auto_router_routing_compression: str | None = None
    auto_router_model_compression: str | None = None

    # complexity-router params
    complexity_router_config: dict | None = None
    complexity_router_default_model: str | None = None

    # adaptive-router params
    adaptive_router_default_model: str | None = None
    adaptive_router_config: dict | None = None
    # quality-router params
    quality_router_config: dict | None = None
    quality_router_default_model: str | None = None

    # Vector Store Params
    vector_store_id: str | None = None
    milvus_text_field: str | None = None
    milvus_db_name: str | None = None
    milvus_partition_names: list[str] | None = None
    valkey_host: str | None = None
    valkey_port: int | None = None
    valkey_password: str | None = None
    valkey_ssl: bool | None = None
    valkey_text_field: str | None = None
    valkey_embedding_field: str | None = None

    @field_validator("daily_reset_time")
    @classmethod
    def _daily_reset_time_is_utc_hh_mm(cls, value: str | None) -> str | None:
        if value is not None:
            parse_daily_reset_time(value)
        return value

    @field_validator("timeout")
    @classmethod
    def normalize_timeout(
        cls, value: float | str | httpx.Timeout | SDKTimeout | None
    ) -> float | str | httpx.Timeout | None:
        return CompletionTimeout.normalize(value) if isinstance(value, (httpx.Timeout, SDKTimeout)) else value

    @field_validator("provider_affinity_header")
    @classmethod
    def validate_provider_affinity_header(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_provider_affinity_header_name(value)

    @model_validator(mode="before")
    @classmethod
    def preprocess_input_data(cls, data: object) -> object:
        """
        Pre-process input data before validation:
        1. Filter out reserved Python keywords ('self', 'params', '__class__') to prevent
           'got multiple values for argument' errors when user data contains these keys.
        2. Convert max_retries from string to int if needed.
        """
        if isinstance(data, dict):
            filtered: Final[dict[str, object]] = {k: v for k, v in data.items() if k not in _RESERVED_INIT_KEYS}
            apply_best_effort_alias(filtered)
            if "max_retries" in filtered and isinstance(filtered["max_retries"], str):
                filtered["max_retries"] = int(filtered["max_retries"]) if filtered["max_retries"].strip() else None
            return filtered
        return data

    @field_validator("drop_params", mode="before")
    @classmethod
    def coerce_drop_params(cls, value: object) -> bool | str | None:
        normalized: Final = normalize_drop_params(value)
        if normalized is not None:
            return normalized
        if isinstance(value, str):
            return value
        if value is not None:
            verbose_logger.warning("drop_params=%r is not a flag value, treating it as unset", value)
        return None

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None) -> object:
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> object:
        # Allow dictionary-style access to attributes
        return _OPAQUE_VALUE.validate_python(getattr(self, key))

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class LiteLLM_Params(GenericLiteLLMParams):
    """
    LiteLLM Params with 'model' requirement - used for completions
    """

    if TYPE_CHECKING:

        def __init__(self, *, model: str, **data: object) -> None: ...  # kwargs-ok: provider fields vary by model

    model: str
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None) -> object:
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> object:
        # Allow dictionary-style access to attributes
        return _OPAQUE_VALUE.validate_python(getattr(self, key))

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class updateLiteLLMParams(GenericLiteLLMParams):
    # This class is used to update the LiteLLM_Params
    # only differece is model is optional
    if TYPE_CHECKING:

        def __init__(self, *, model: str | None = None, **data: object) -> None: ...  # kwargs-ok: per-provider

    model: str | None = None


class updateDeployment(LiteLLMBaseModel):
    model_name: str | None = None
    litellm_params: updateLiteLLMParams | None = None
    model_info: ModelInfo | None = None
    blocked: bool | None = None

    model_config = ConfigDict(protected_namespaces=())


class LiteLLMParamsTypedDict(TypedDict, total=False):
    model: str
    custom_llm_provider: str | None
    tpm: int | None
    rpm: int | None
    itpm: int | None
    otpm: int | None
    tpd: ReadOnly[int | None]
    rpd: ReadOnly[int | None]
    daily_reset_time: ReadOnly[str | None]
    tpm_counts_cached_tokens: ReadOnly[bool | None]
    order: int | None
    weight: ReadOnly[int | float | None]
    max_parallel_requests: int | None
    api_key: str | None
    api_base: str | None
    api_version: str | None
    responses_api_version: ReadOnly[str | None]
    timeout: float | str | httpx.Timeout | SDKTimeout | None  # writable-ok: preserve timeout updates
    stream_timeout: float | str | None
    timeout_by_service_tier: ReadOnly[Mapping[str, float] | None]
    stream_timeout_by_service_tier: ReadOnly[Mapping[str, float] | None]
    max_retries: int | None
    organization: list | str | None  # for openai orgs
    provider_affinity_header: ReadOnly[str | None]
    configurable_clientside_auth_params: (
        CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS  # for allowing api base switching on finetuned models
    )
    ## DROP PARAMS ##
    drop_params: bool | None
    ## RESPONSES API → CHAT COMPLETIONS BRIDGE ##
    use_chat_completions_api: bool | None
    ## PASS-THROUGH ENDPOINTS ##
    use_in_pass_through: bool | None
    kubernetes_pod_discovery: ReadOnly[bool | None]
    check_provider_endpoint: ReadOnly[bool | None]
    litellm_credential_name: str | None
    ## UNIFIED PROJECT/REGION ##
    region_name: str | None
    ## VERTEX AI ##
    vertex_project: str | None
    vertex_location: str | None
    ## AWS BEDROCK / SAGEMAKER ##
    aws_access_key_id: str | None
    aws_secret_access_key: str | None
    aws_region_name: str | None
    aws_bedrock_project_id: str | None
    ## AWS S3 VECTORS ##
    vector_bucket_name: str | None
    index_name: str | None
    embedding_model: str | None
    ## IBM WATSONX ##
    watsonx_region_name: str | None
    ## CUSTOM PRICING ##
    input_cost_per_token: float | None
    output_cost_per_token: float | None
    cost_per_second: ReadOnly[float | None]
    input_cost_per_second: float | None
    input_cost_per_text_message: ReadOnly[float | None]
    output_cost_per_video: ReadOnly[float | None]
    output_cost_per_second: float | None
    output_cost_per_second_480p: ReadOnly[float | None]
    output_cost_per_second_720p: ReadOnly[float | None]
    output_cost_per_second_768p: ReadOnly[float | None]
    output_cost_per_second_2k: ReadOnly[float | None]
    output_cost_per_second_1080p: float | None
    output_cost_per_video_clip: ReadOnly[Mapping[str, Mapping[str, float]] | None]
    output_cost_per_second_4k: ReadOnly[float | None]
    num_retries: int | None
    ## MOCK RESPONSES ##
    mock_response: str | ModelResponse | Exception | None

    # routing params
    # use this for tag-based routing
    tags: list[str] | None
    # regex patterns matched against request headers (e.g. "^User-Agent:\\s*claude-code\\/")
    tag_regex: list[str] | None

    # deployment budgets
    max_budget: float | None
    budget_duration: str | None
    keepalive_seconds: float | None
    allow_client_keepalive_override: bool | None

    # per-deployment cooldown override
    cooldown_time: float | None


class DeploymentTypedDict(TypedDict, total=False):
    model_name: Required[str]
    litellm_params: Required[LiteLLMParamsTypedDict]
    model_info: dict


SPECIAL_MODEL_INFO_PARAMS = tuple(MirroredPricingParams.model_fields)


class Deployment(LiteLLMBaseModel):
    model_name: str
    litellm_params: LiteLLM_Params
    model_info: ModelInfo
    # admin-toggled pause flag; mirrors LiteLLM_ProxyModelTable.blocked. None means "don't set it
    # on create" -- the Prisma column defaults to False -- rather than "explicitly unblocked".
    blocked: bool | None = None

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    def __init__(
        self,
        model_name: str,
        litellm_params: LiteLLM_Params,
        model_info: ModelInfo | dict | None = None,
        **params: object,
    ) -> None:
        if model_info is None:
            model_info = ModelInfo()
        elif isinstance(model_info, dict):
            model_info = ModelInfo(**model_info)

        for key in SPECIAL_MODEL_INFO_PARAMS:  # ensures custom pricing info is consistently in 'model_info'
            field = getattr(litellm_params, key, None)
            if field is not None:
                setattr(model_info, key, field)

        super().__init__(
            model_info=model_info,
            model_name=model_name,
            litellm_params=litellm_params,
            **params,
        )

    def to_json(self, **kwargs):
        try:
            return self.model_dump(**kwargs)
        except Exception:
            # if using pydantic v1
            return self.dict(**kwargs)

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default=None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> object:
        # Allow dictionary-style access to attributes
        return _OPAQUE_VALUE.validate_python(getattr(self, key))

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


@dataclass(frozen=True, slots=True)
class DiscoveredDeploymentModelInfo:
    deployment: Mapping[str, object]
    limits: Mapping[str, int]
    limits_by_model: Mapping[str, Mapping[str, int]] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class DeploymentModelListingInfo:
    """What the deployments behind a model name contribute to its OpenAI-compatible listing entry.

    ``cost_map_keys`` are the names those deployments' underlying models are known by in
    ``litellm.model_cost`` (``base_model`` when set, else ``litellm_params.model``), which
    is what a request actually reaches; the public model name they are listed under is an
    arbitrary alias and often absent from the cost map. Keys are deduplicated in config
    order, so the ordinary group -- several interchangeable deployments of one model --
    carries exactly one. The token limits are the widest explicitly set in any
    deployment's ``model_info``, which outrank anything the cost map says.
    """

    cost_map_keys: tuple[str, ...]
    max_input_tokens: int | None
    max_output_tokens: int | None


class RouterErrors(enum.Enum):
    """
    Enum for router specific errors with common codes
    """

    user_defined_ratelimit_error = "Deployment over user-defined ratelimit."
    max_parallel_requests_exceeded = "Deployment has all max_parallel_requests slots in use."
    no_deployments_available = "No deployments available for selected model"
    all_deployments_in_cooldown = "All deployments for selected model are in cooldown"
    no_deployments_with_tag_routing = "Not allowed to access model due to tags configuration"
    no_deployments_with_provider_budget_routing = "No deployments available - crossed budget"
    no_healthy_deployments = "There are no healthy deployments for this model"
    only_strategy_marker_deployments = (
        "Every deployment for it is a strategy router marker (auto_router/...), which is not a callable "
        "model, and no pre-routing strategy selected a deployment for this request"
    )


class AllowedFailsPolicy(LiteLLMBaseModel):
    """
    Use this to set a custom number of allowed fails/minute before cooling down a deployment
    If `AuthenticationErrorAllowedFails = 1000`, then 1000 AuthenticationError will be allowed before cooling down a deployment

    Mapping of Exception type to allowed_fails for each exception
    https://docs.litellm.ai/docs/exception_mapping
    """

    BadRequestErrorAllowedFails: int | None = None
    AuthenticationErrorAllowedFails: int | None = None
    TimeoutErrorAllowedFails: int | None = None
    RateLimitErrorAllowedFails: int | None = None
    ContentPolicyViolationErrorAllowedFails: int | None = None
    InternalServerErrorAllowedFails: int | None = None
    ServiceUnavailableErrorAllowedFails: int | None = None
    BadGatewayErrorAllowedFails: int | None = None
    NotFoundErrorAllowedFails: int | None = None


class AlertingConfig(LiteLLMBaseModel):
    """
    Use this configure alerting for the router. Receive alerts on the following events
    - LLM API Exceptions
    - LLM Responses Too Slow
    - LLM Requests Hanging

    Args:
        webhook_url: str            - webhook url for alerting, slack provides a webhook url to send alerts to
        alerting_threshold: Optional[float] = None - threshold for slow / hanging llm responses (in seconds)
    """

    webhook_url: str
    alerting_threshold: float | None = 300


@functools.cache
def _resolved_annotations(model_class: type[object]) -> Mapping[str, object]:
    """Resolve a class's annotations, keeping each resolved annotation opaque."""
    return MappingProxyType(get_type_hints(model_class))


class PriceTier(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    range: tuple[float, float]
    costs: Mapping[str, float]


class DeploymentPricing(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    costs: Mapping[str, float]
    tiered_pricing: tuple[PriceTier, ...] = ()


class ModelGroupInfo(LiteLLMBaseModel):
    model_group: str
    providers: list[str]
    max_input_tokens: float | None = None
    max_output_tokens: float | None = None
    input_cost_per_token: float | None = None
    output_cost_per_token: float | None = None
    input_cost_per_pixel: float | None = None
    mode: (
        str
        | Literal[
            "chat", "embedding", "completion", "image_generation", "audio_transcription", "rerank", "moderations", "ocr"
        ]
        | None
    ) = Field(default="chat")
    tpm: int | None = None
    rpm: int | None = None
    itpm: int | None = None
    otpm: int | None = None
    supports_parallel_function_calling: bool = Field(default=False)
    supports_vision: bool = Field(default=False)
    supports_web_search: bool = Field(default=False)
    supports_url_context: bool = Field(default=False)
    supports_continuation: bool = Field(default=False)
    supports_reasoning: bool = Field(default=False)
    supports_function_calling: bool = Field(default=False)
    supports_fast_mode: bool = Field(default=False)
    supported_reasoning_efforts: tuple[str, ...] | None = Field(default=None)
    supported_openai_params: list[str] | None = Field(default=[])
    configurable_clientside_auth_params: CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS = None
    description: str | None = None
    supported_endpoints: tuple[str, ...] | None = None
    deployment_pricing: tuple[DeploymentPricing, ...] = ()

    def __init__(self, **data: object) -> None:
        for field_name, field_type in _resolved_annotations(self.__class__).items():
            if field_type is bool and data.get(field_name) is None:
                data[field_name] = False
        super().__init__(**data)


class SearchToolLiteLLMParams(TypedDict, total=False):
    """
    LiteLLM params for search tools.
    Search tools don't require a 'model' field like regular deployments.
    """

    search_provider: Required[SearchProvider]
    api_key: str | None
    api_base: str | None
    timeout: float | str | httpx.Timeout | None
    max_retries: int | None
    input_cost_per_query: ReadOnly[float | None]
    search_tool_name: ReadOnly[str | None]


class SearchToolInfoTypedDict(TypedDict, total=False):
    """Optional metadata about a search tool."""

    description: str


class SearchToolTypedDict(TypedDict, total=False):
    """
    Configuration for a search tool in the router.

    Example:
        {
            "search_tool_name": "litellm-search",
            "litellm_params": {
                "search_provider": "perplexity",
                "api_key": "os.environ/PERPLEXITYAI_API_KEY"
            }
        }
    """

    search_tool_name: Required[str]
    litellm_params: Required[SearchToolLiteLLMParams]
    search_tool_info: SearchToolInfoTypedDict


class GuardrailLiteLLMParams(TypedDict, total=False):
    """
    LiteLLM params for guardrails.
    """

    guardrail: Required[str]
    mode: Required[str]
    api_key: str | None
    api_base: str | None
    weight: int | None  # For load balancing


class GuardrailTypedDict(TypedDict, total=False):
    """
    Configuration for a guardrail in the router.
    """

    guardrail_name: Required[str]
    litellm_params: Required[GuardrailLiteLLMParams]
    callback: "CustomGuardrail | None"
    id: str | None  # Unique identifier for the guardrail deployment


class FineTuningConfig(LiteLLMBaseModel):
    custom_llm_provider: Literal["azure", "openai"]


class CustomRoutingStrategyBase:
    async def async_get_available_deployment(
        self,
        model: str,
        messages: list[dict[str, str]] | None = None,
        input: str | list[object] | None = None,
        specific_deployment: bool | None = False,
        request_kwargs: dict[str, object] | None = None,
    ) -> None:
        """
        Asynchronously retrieves the available deployment based on the given parameters.

        Args:
            model (str): The name of the model.
            messages (Optional[List[Dict[str, str]]], optional): The list of messages for a given request. Defaults to None.
            input (Optional[Union[str, List]], optional): The input for a given embedding request. Defaults to None.
            specific_deployment (Optional[bool], optional): Whether to retrieve a specific deployment. Defaults to False.
            request_kwargs (Optional[Dict], optional): Additional request keyword arguments. Defaults to None.

        Returns:
            Returns an element from litellm.router.model_list

        """

    def get_available_deployment(
        self,
        model: str,
        messages: list[dict[str, str]] | None = None,
        input: str | list[object] | None = None,
        specific_deployment: bool | None = False,
        request_kwargs: dict[str, object] | None = None,
    ) -> None:
        """
        Synchronously retrieves the available deployment based on the given parameters.

        Args:
            model (str): The name of the model.
            messages (Optional[List[Dict[str, str]]], optional): The list of messages for a given request. Defaults to None.
            input (Optional[Union[str, List]], optional): The input for a given embedding request. Defaults to None.
            specific_deployment (Optional[bool], optional): Whether to retrieve a specific deployment. Defaults to False.
            request_kwargs (Optional[Dict], optional): Additional request keyword arguments. Defaults to None.

        Returns:
            Returns an element from litellm.router.model_list

        """


class RouterGeneralSettings(LiteLLMBaseModel):
    async_only_mode: bool = Field(default=False)  # this will only initialize async clients. Good for memory utils
    pass_through_all_models: bool = Field(
        default=False
    )  # if passed a model not llm_router model list, pass through the request to litellm.acompletion/embedding


class RouterRateLimitErrorBasic(ValueError):
    """
    Raise a basic error inside helper functions.
    """

    status_code: Final = 429

    def __init__(
        self,
        model: str,
    ) -> None:
        self.model = model
        _message: Final = f"{RouterErrors.no_deployments_available.value}."
        super().__init__(_message)


class RouterErrorTypes(str, enum.Enum):
    rate_limit_error = "rate_limit_error"
    all_deployments_in_cooldown = "all_deployments_in_cooldown"


class RouterRateLimitError(ValueError):
    status_code: Final = 429
    cooldown_deployments: tuple[CooldownDeploymentInfo, ...] | None = None

    def __init__(
        self,
        model: str,
        cooldown_time: float,
        enable_pre_call_checks: bool,
        cooldown_list: Sequence[object],
        model_ids: Sequence[str] = (),
        cooldown_deployments: Sequence[CooldownDeploymentInfo] | None = None,
    ) -> None:
        self.model = model
        self.cooldown_time = cooldown_time
        self.enable_pre_call_checks = enable_pre_call_checks
        self.cooldown_list = cooldown_list
        self.cooldown_deployments = None if cooldown_deployments is None else tuple(cooldown_deployments)
        self.all_deployments_in_cooldown = bool(model_ids) and frozenset(model_ids) <= frozenset(cooldown_list)
        self.type = (
            RouterErrorTypes.all_deployments_in_cooldown.value
            if self.all_deployments_in_cooldown
            else RouterErrorTypes.rate_limit_error.value
        )
        _reason: Final = (
            f" {RouterErrors.all_deployments_in_cooldown.value}." if self.all_deployments_in_cooldown else ""
        )
        _message: Final = (
            f"{RouterErrors.no_deployments_available.value}, Try again in {cooldown_time} seconds.{_reason} "
            f"Passed model={model}. pre-call-checks={enable_pre_call_checks}, cooldown_list={cooldown_list}"
        )
        super().__init__(_message)


class RouterModelGroupAliasItem(TypedDict):
    model: str
    hidden: bool  # if 'True', don't return on `.get_model_list`


class RetryAttemptRecord(TypedDict):
    model_group: ReadOnly[str | None]
    deployment_id: ReadOnly[str | None]
    model: ReadOnly[str | None]
    base_model: ReadOnly[str | None]
    exception_type: ReadOnly[str]
    exception_string: ReadOnly[str]
    attempted_retries: ReadOnly[int | None]


VALID_LITELLM_ENVIRONMENTS = [
    "development",
    "staging",
    "production",
]


class RoutingStrategy(enum.Enum):
    LEAST_BUSY = "least-busy"
    LATENCY_BASED = "latency-based-routing"
    COST_BASED = "cost-based-routing"
    USAGE_BASED_ROUTING_V2 = "usage-based-routing-v2"
    USAGE_BASED_ROUTING = "usage-based-routing"
    PROVIDER_BUDGET_LIMITING = "provider-budget-routing"


class GenericBudgetWindowDetails(LiteLLMBaseModel):
    """Details about a provider's budget window"""

    budget_start: float
    spend_key: str
    start_time_key: str
    ttl_seconds: int


class FallbackAccessCheck(Protocol):
    """
    Decides whether the caller behind `request_kwargs` may be served by fallback `model`.

    The router runs it before every cross-model-group fallback attempt and skips targets it
    rejects, so a fallback can never reach a model the caller could not have requested directly.
    """

    async def __call__(self, *, model: str, request_kwargs: Mapping[str, object], ctx: "RouterContext") -> bool: ...


class FallbackBudgetCheck(Protocol):
    """
    Decides whether the caller behind `request_kwargs` is still within budget for fallback `model`.

    Budget is enforced once during auth, against the *requested* model group. A fallback target is
    chosen later, inside the router, so a zero-cost group that falls back to a priced one bills
    without any budget gate. The router runs this before every cross-model-group fallback attempt
    and skips targets it rejects, leaving the free attempt itself untouched.
    """

    async def __call__(self, *, model: str, request_kwargs: Mapping[str, object], ctx: "RouterContext") -> bool: ...


class FallbackRateLimitCheck(Protocol):
    """
    Decides whether the caller behind `request_kwargs` still has per-model rate limit capacity on fallback `model`.

    The limiter admits a request once, against the *requested* model group, so a provider failure would hand
    the caller a fallback group whose per-model limits were never checked. The router runs this before every
    cross-model-group fallback attempt, skips rejected targets, and an implementation reserves capacity when
    it admits so concurrent failovers cannot all pass.
    """

    async def __call__(self, *, model: str, request_kwargs: Mapping[str, object], ctx: "RouterContext") -> bool: ...


class AutoRouterCapabilityLimit(Protocol):
    """
    Resolves how many complexity routers may claim each licensed capability right now; None means unlimited.

    The Router calls it on every registration and limit query instead of caching the answer, so the
    proxy can keep the limit on its license object (re-verified on config load) rather than hand
    over a snapshot.
    """

    def __call__(self) -> int | None: ...


class LiteLLM_RouterFileObject(TypedDict, total=False):
    """
    Tracking the litellm params hash, used for mapping the file id to the right model
    """

    litellm_params_sensitive_credential_hash: str
    file_object: OpenAIFileObject


@dataclass
class MockRouterTestingParams:
    mock_testing_fallbacks: bool | None = None
    mock_testing_context_fallbacks: bool | None = None
    mock_testing_content_policy_fallbacks: bool | None = None

    @classmethod
    def from_kwargs(cls, kwargs: dict) -> "MockRouterTestingParams":
        from litellm.secret_managers.main import str_to_bool

        def extract_bool_param(name: str) -> bool | None:
            value: Final = kwargs.pop(name, None)
            return str_to_bool(value) if isinstance(value, str) else value

        return cls(
            mock_testing_fallbacks=extract_bool_param("mock_testing_fallbacks"),
            mock_testing_context_fallbacks=extract_bool_param("mock_testing_context_fallbacks"),
            mock_testing_content_policy_fallbacks=extract_bool_param("mock_testing_content_policy_fallbacks"),
        )


_HEADER_NAME: Final = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_HEADER_VALUE: Final = re.compile(r"^[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?$")
_RESERVED_LLM_API_HEADER_PREFIXES: Final = ("x-litellm-", "x-amz-", "x-mcp-", "x-pass-", "typesafe-danger-zone-")
_RESERVED_LLM_API_HEADERS: Final = (
    frozenset(
        {
            "authorization",
            "proxy-authorization",
            "cookie",
            "host",
            "content-length",
            "content-type",
            "transfer-encoding",
            "connection",
            "keep-alive",
            "proxy-connection",
            "te",
            "trailer",
            "upgrade",
            "expect",
            "content-encoding",
            "accept-encoding",
            "anthropic-beta",
            "anthropic-version",
            "chatgpt-account-id",
            "openai-organization",
        }
    )
    | SpecialHeaders.litellm_credential_header_names()
)


_REMOVED_FROM_CLIENT_HEADERS: Final = frozenset(header.value.lower() for header in SpecialHeaders)


def _checked_header_name(value: str, *, field: str, reserved_allowed: bool) -> str:
    if _HEADER_NAME.fullmatch(value) is None:
        raise ValueError(f"{field} must be an HTTP header name, got {value!r}")
    lowered: Final = value.lower()
    if not reserved_allowed and (
        lowered in _RESERVED_LLM_API_HEADERS or lowered.startswith(_RESERVED_LLM_API_HEADER_PREFIXES)
    ):
        raise ValueError(
            f"{field} cannot be {value!r}: the proxy, the HTTP client or the provider's integration owns it"
        )
    return value


class LlmApiHeaderValue(LiteLLMBaseModel):
    """One ordered entry of an ``LlmApiHeaderMapping``: the first ``match`` that fits the source header sets the
    header to ``value``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match: Annotated[str, Field(min_length=1)]
    value: str

    @field_validator("value")
    @classmethod
    def _value_is_a_header_value(cls, value: str) -> str:
        if _HEADER_VALUE.fullmatch(value) is None:
            raise ValueError("value must be non-empty printable ASCII, with no line break and no edge space")
        return value


class LlmApiHeaderMapping(LiteLLMBaseModel):
    """Sets ``header`` on the call to a model group's LLM API from a header of the client request, so a client
    names itself to a backend by a header it already sends (its ``User-Agent``), and the proxy admin decides what
    the backend is told.

    The first entry of ``mappings`` whose ``match`` fits ``source_header`` picks ``value``, which the admin wrote:
    the source header's text is never copied. ``match`` is a case-sensitive shell-style wildcard (``claude-cli/*``)
    tested against the first characters of the source header. No source header, or no match, sets nothing. A
    ``header`` the client sent itself (as a request header) is kept unless ``override`` is true, which never
    forwards the client's own request header of that name to a group the mapping applies to, matched or not.
    A request that sets ``headers`` in its body keeps them as sent and gets no derived header, unless the proxy
    forwards client headers for it, which replace them as they always did.

    ``source_header`` cannot be a header the proxy treats specially as a credential or an MCP selector
    (``SpecialHeaders``): the proxy removes them from the request headers unless
    ``general_settings.forward_llm_provider_auth_headers`` is on, and a mapping must not read a provider key or
    token. Other headers the proxy removes before a mapping reads them are not checked, and a mapping on one never
    matches: the header named by ``general_settings.litellm_key_header_name``, ``litellm-disable-message-redaction``
    when the key or team has no opt-in, and cookies on IAP-authenticated requests.

    The mapping applies to the model groups ``model_group_settings.forward_client_headers_to_llm_api`` covers, for
    the group the request names. A router fallback keeps or drops the derived header as it does any forwarded
    client header. The value is a label the client chooses by what it sends, not an identity: the backend must not
    use it to authorise or to bill.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    header: str
    source_header: str
    mappings: Annotated[tuple[LlmApiHeaderValue, ...], Field(min_length=1)]
    override: bool = False

    @field_validator("header")
    @classmethod
    def _header_is_settable(cls, header: str) -> str:
        return _checked_header_name(header, field="header", reserved_allowed=False)

    @field_validator("source_header")
    @classmethod
    def _source_header_is_readable(cls, source_header: str) -> str:
        checked: Final = _checked_header_name(source_header, field="source_header", reserved_allowed=True)
        if checked.lower() in _REMOVED_FROM_CLIENT_HEADERS:
            raise ValueError(
                f"source_header cannot be {checked!r}: it is a credential or MCP header the proxy treats "
                f"specially, and a mapping does not read those"
            )
        return checked


class ModelGroupSettings(LiteLLMBaseModel):
    forward_client_headers_to_llm_api: list[str] | None = None
    llm_api_header_mappings: tuple[LlmApiHeaderMapping, ...] | None = None

    @field_validator("llm_api_header_mappings")
    @classmethod
    def _one_mapping_per_header(
        cls, mappings: tuple[LlmApiHeaderMapping, ...] | None
    ) -> tuple[LlmApiHeaderMapping, ...] | None:
        headers: Final = [mapping.header.lower() for mapping in mappings or ()]
        duplicates: Final = sorted({header for header in headers if headers.count(header) > 1})
        if duplicates:
            raise ValueError(f"llm_api_header_mappings has more than one mapping for {', '.join(duplicates)}")
        return mappings


class PreRoutingHookResponse(LiteLLMBaseModel):
    """
    Response object from the pre-routing hook.

    Allows the Pre-Routing Hook to return a modified model and messages.

    Add fields that you expect to be modified by the pre-routing hook.
    """

    model: str
    messages: list[dict[str, object]] | None
    routing_decision: StandardLoggingRoutingDecision | None = None
    session_affinity_ttl_seconds: int | None = None
    session_affinity_conversation_id: str | None = None
    litellm_params: Mapping[str, object] | None = None


_PreRoutingStrategyT_co = TypeVar("_PreRoutingStrategyT_co", covariant=True)


@dataclass(frozen=True, slots=True)
class TaggedPreRoutingStrategy(Generic[_PreRoutingStrategyT_co]):
    """A pre-routing strategy paired with the deployment `tags` it was registered under."""

    tags: tuple[str, ...]
    strategy: _PreRoutingStrategyT_co
    definition_fingerprint: str | None = None
    deployment: Deployment | None = None


@dataclass(frozen=True, slots=True)
class BaselineRouteStamp:
    router_name: str
    baseline_model: str
    baseline_deployment_id: str
    request_parameters: Mapping[str, JsonValue] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class ConsumedRequestTagsStamp:
    """The model group a tagged router rewrote to, plus the request tags spent selecting it."""

    model_group: str
    tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BaggageMappedTagsStamp:
    """Request tags added by baggage mappings, which classify spend and budgets but never select deployments.

    The serving deployment's own tags are kept beside them, so a mapped tag that the deployment also carries
    still picks that deployment's guardrail mode.
    """

    tags: tuple[str, ...]
    serving_deployment_tags: tuple[str, ...] = ()


@runtime_checkable
class PreRoutingStrategy(Protocol):
    """Structural interface shared by the auto / complexity / adaptive / quality routers."""

    async def async_pre_routing_hook(
        self,
        model: str,
        request_kwargs: dict[str, object],
        messages: list[dict[str, object]] | None = None,
        input: "str | list[object] | None" = None,
        specific_deployment: bool | None = False,
        call_type: str | None = None,
    ) -> "PreRoutingHookResponse | None": ...


class RoutingContext(LiteLLMBaseModel):
    """
    Passed through a Router's `plugins` pipeline before the routing decision is made.

    Each plugin reads and mutates this object; the next plugin sees the previous
    plugin's changes. `candidate_models` narrows as the pipeline runs -- Router
    only selects a deployment whose `litellm_params.model` survives the pipeline.

    `raw_messages` and `structured_messages` mirror the pattern
    `CustomGuardrail.apply_guardrail` uses: the message shape differs by API
    surface (chat completions, Anthropic /v1/messages, Responses API `input`,
    ...), so plugins that need a stable, provider-agnostic shape should read
    `structured_messages` (normalized to OpenAI chat-completions format);
    plugins that need the exact original payload can read `raw_messages`.
    """

    raw_messages: list[dict[str, object]]
    structured_messages: list[dict[str, object]]
    candidate_models: list[str]
    metadata: dict[str, object] = Field(default_factory=dict)
    signals: dict[str, object] = Field(default_factory=dict)


@runtime_checkable
class RoutingPlugin(Protocol):
    """Interface a custom routing plugin must implement to run in `Router(plugins=[...])`."""

    async def run(self, context: RoutingContext) -> RoutingContext: ...


@runtime_checkable
class ClassifierPlugin(Protocol):
    """Interface a custom classifier must implement to run as the complexity router's classifier_type='custom'.

    `classify` returns the name of the tier the request belongs to (a built-in tier value or label,
    or a tier_definitions name), or None to decline and let classifier_fallback decide.

    The context's `candidate_models` is an informational snapshot of every tier's models, unlike
    the narrowing surface RoutingPlugin filters: the returned tier decides the pool, so mutating
    the list is a no-op.
    """

    async def classify(self, context: RoutingContext) -> str | None: ...


class RequestType(str, enum.Enum):
    """Fixed v0 taxonomy. User-extensible types come in v1."""

    CODE_GENERATION = "code_generation"
    CODE_UNDERSTANDING = "code_understanding"
    TECHNICAL_DESIGN = "technical_design"
    ANALYTICAL_REASONING = "analytical_reasoning"
    WRITING = "writing"
    FACTUAL_LOOKUP = "factual_lookup"
    GENERAL = "general"


class AdaptiveRouterWeights(LiteLLMBaseModel):
    quality: float = Field(default=0.7, ge=0.0, le=1.0)
    cost: float = Field(default=0.3, ge=0.0, le=1.0)

    @field_validator("cost")
    @classmethod
    def _weights_sum_to_one(cls, v: float, info):
        q: Final = info.data.get("quality", 0.7)
        if abs(q + v - 1.0) > 0.001:
            raise ValueError(f"weights must sum to 1.0, got quality={q} + cost={v} = {q + v}")
        return v


class AdaptiveRouterConfig(LiteLLMBaseModel):
    available_models: list[str]
    weights: AdaptiveRouterWeights = Field(default_factory=AdaptiveRouterWeights)


class AdaptiveRouterPreferences(LiteLLMBaseModel):
    """model_info.adaptive_router_preferences — declared by each model."""

    model_config = ConfigDict(use_enum_values=False)

    quality_tier: int = Field(ge=1, le=3)
    strengths: list[RequestType] = Field(default_factory=list)


def reject_server_owned_wif_params(body: Mapping[str, object]) -> None:
    """Raise ``ValueError`` if a mapping that did not come from deployment config carries a
    server-owned workload identity federation or OAuth token-exchange field, or an ``api_key``
    holding an ``oidc/`` secret reference.

    These are never settable inline on a client surface, with or without a client-side credential
    opt-in. Naming a stored credential that already holds them is the other way in and has its own
    gate: ``_check_banned_params`` resolves ``litellm_credential_name`` and refuses a credential
    carrying one of these server-owned fields.
    This lives here rather than under ``litellm.proxy`` so the router can call it on a
    post-authentication merge without core importing from the proxy package.
    """
    reject_server_owned_wif_fields(body)
    if holds_api_key_secret_reference(body):
        raise ValueError(_API_KEY_SECRET_REFERENCE_REJECTION)


def reject_server_owned_wif_fields(body: Mapping[str, object]) -> None:
    """``reject_server_owned_wif_params`` without the ``oidc/`` api_key check, for the deployment writes whose
    role gate already refuses a non-admin setting one."""
    submitted_names: Final = frozenset(key.removesuffix("[]") for key in body)
    for param in _server_owned_wif_litellm_params:
        if param in submitted_names:
            raise ValueError(
                f"Rejected Request: {param} is a server-owned {server_owned_param_kind(param)} parameter "
                "and cannot be set in a request body. A proxy admin configures it on the deployment "
                "or on a stored credential."
            )


def server_owned_param_kind(param: str) -> str:
    if param == "anthropic_auth_type":
        return "Anthropic authentication"
    if param in _github_copilot_oauth_litellm_params:
        return "GitHub Copilot authentication"
    return "workload identity federation or OAuth token exchange"


_FORWARDED_HEADER_DIGEST_KEY: Final = secrets.token_bytes(32)


def _forwarded_header_digest(value: object) -> str:
    return hmac.new(_FORWARDED_HEADER_DIGEST_KEY, str(value).encode(), hashlib.sha256).hexdigest()


class ForwardedClientHeaders(BaseModel):
    """The client headers the proxy copied into a request's ``headers``, stamped on its ``proxy_server_request``
    as a keyed digest of each value under its lowercased name, so the logged stamp reveals no header value.
    ``model_group_scoped`` is true when only a model group's ``forward_client_headers_to_llm_api`` scope admitted
    them, so a fallback group re-checks that scope."""

    model_config = ConfigDict(frozen=True)

    digests: Mapping[str, str]
    model_group_scoped: bool

    @classmethod
    def of(cls, headers: Mapping[str, object], *, model_group_scoped: bool) -> "ForwardedClientHeaders":
        return cls(
            digests={name.lower(): _forwarded_header_digest(value) for name, value in headers.items()},
            model_group_scoped=model_group_scoped,
        )

    def still_forwarded(self, name: str, value: object) -> bool:
        """Whether ``name`` still holds the value the proxy forwarded, rather than one a later hook set."""
        stamped: Final = self.digests.get(name.lower())
        return stamped is not None and hmac.compare_digest(stamped, _forwarded_header_digest(value))
