from litellm.types.llms.base import LiteLLMBaseModel
from typing import TYPE_CHECKING
from .utils import AdminApiKeySecretReference as _AdminApiKeySecretReference
from collections.abc import Sequence
from .llms.aws_session_tag import AwsSessionTag
from .utils import CustomPricingLiteLLMParams
from typing_extensions import TypedDict
from pydantic import Field
from pydantic import ConfigDict
from typing import Annotated
from pydantic import field_validator
from pydantic import model_validator
from typing import Final
from openai import Timeout as SDKTimeout
from collections.abc import Mapping
from litellm.litellm_core_utils.provider_affinity import validate_provider_affinity_header_name
from litellm.litellm_core_utils.core_helpers import normalize_drop_params
from pydantic import WrapValidator
from pydantic import ValidatorFunctionWrapHandler
from pydantic import ValidationInfo
from pydantic import ValidationError
from pydantic import TypeAdapter
from types import MappingProxyType
import datetime
import re
import httpx
from pydantic import BeforeValidator
from .utils import ModelResponse
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout
from litellm._logging import verbose_logger
from typing import TypeVar
from pydantic import BaseModel

_OPAQUE_VALUE: Final = TypeAdapter(object)


class ConfigurableClientsideParamsCustomAuth(TypedDict):
    api_base: str


CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS = list[str | ConfigurableClientsideParamsCustomAuth] | None


def _reject_bool_keepalive_timeout(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError(  # noqa: TRY004  # Pydantic BeforeValidator only converts ValueError to ValidationError
            "keepalive_timeout must be a non-negative number, not a boolean"
        )
    return value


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
