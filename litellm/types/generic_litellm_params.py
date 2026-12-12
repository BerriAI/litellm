"""
Deployment params and the router types a completion needs, kept apart from the Router-only types in router.py
"""

import datetime
import enum
import re
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Literal,
    TypeAlias,
    TypeVar,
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
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout
from litellm.litellm_core_utils.core_helpers import normalize_drop_params
from litellm.litellm_core_utils.provider_affinity import validate_provider_affinity_header_name
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.bedrock import AwsSessionTag
from litellm.types.utils import (
    OIDC_SECRET_REFERENCE_PREFIX as _OIDC_SECRET_REFERENCE_PREFIX,
)
from litellm.types.utils import (
    AdminApiKeySecretReference as _AdminApiKeySecretReference,
)
from litellm.types.utils import (
    CooldownDeploymentInfo,
    CustomPricingLiteLLMParams,
    MirroredPricingParams,
    ModelResponse,
)
from litellm.types.utils import (
    server_owned_wif_litellm_params as _server_owned_wif_litellm_params,
)

AllowedModelRegion: TypeAlias = Literal["eu", "us"]


_OPAQUE_VALUE: Final = TypeAdapter(object)


class SilentExperimentFlag(TypedDict, total=False):
    is_silent_experiment: ReadOnly[bool]


class ConfigurableClientsideParamsCustomAuth(TypedDict):
    api_base: str


CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS = list[str | ConfigurableClientsideParamsCustomAuth] | None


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
    # time to first model output on async streams, excluding lifecycle and keepalive frames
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
            filtered: Final = {k: v for k, v in data.items() if k not in _RESERVED_INIT_KEYS}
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


@dataclass(frozen=True, slots=True)
class BaselineRouteStamp:
    router_name: str
    baseline_model: str
    baseline_deployment_id: str
    request_parameters: Mapping[str, JsonValue] | None = field(default=None, repr=False)


__all__ = [
    "CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS",
    "_DAILY_RESET_TIME_PATTERN",
    "_OPAQUE_VALUE",
    "_RESERVED_INIT_KEYS",
    "_STRICT_LITELLM_PARAMS",
    "_WIF_POINTER_FIELDS",
    "AllowedModelRegion",
    "BaselineRouteStamp",
    "ConfigurableClientsideParamsCustomAuth",
    "CredentialLiteLLMParams",
    "GenericLiteLLMParams",
    "LiteLLM_Params",
    "ModelAccessWindow",
    "ModelInfo",
    "RouterErrorTypes",
    "RouterErrors",
    "RouterRateLimitError",
    "SilentExperimentFlag",
    "_StrictlyValidatedParams",
    "_api_key_secret_reference",
    "_as_utc",
    "_none_when_malformed_outside_strict_validation",
    "_reject_bool_keepalive_timeout",
    "_whole_float_as_int",
    "holds_api_key_secret_reference",
    "holds_secret_pointer",
    "parse_daily_reset_time",
    "server_owned_wif_fields_named",
    "server_owned_wif_fields_present",
    "server_owned_wif_fields_written",
    "updateLiteLLMParams",
    "validate_litellm_params_strictly",
]
