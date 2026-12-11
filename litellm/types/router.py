from litellm._lazy_imports import resolve_lazy_attribute

"""
litellm.Router Types - includes RouterConfig, UpdateRouterConfig, ModelInfo etc
"""

import enum
import functools
import hashlib
import hmac
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
    get_type_hints,
)

import httpx
from openai import Timeout as SDKTimeout
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)
from typing_extensions import Protocol, ReadOnly, Required, TypedDict, runtime_checkable

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.router_weights import RouterWeights

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.router_api import RoutingContext as RouterContext

import datetime as datetime
import re as re
from collections.abc import Container as Container
from typing import ClassVar as ClassVar
from zoneinfo import ZoneInfo as ZoneInfo
from zoneinfo import ZoneInfoNotFoundError as ZoneInfoNotFoundError

from pydantic import BeforeValidator as BeforeValidator
from pydantic import StrictInt as StrictInt
from pydantic import TypeAdapter as TypeAdapter
from pydantic import ValidationError as ValidationError
from pydantic import ValidationInfo as ValidationInfo
from pydantic import ValidatorFunctionWrapHandler as ValidatorFunctionWrapHandler
from pydantic import WrapValidator as WrapValidator

from litellm._logging import verbose_logger as verbose_logger
from litellm._uuid import uuid as uuid
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout as CompletionTimeout
from litellm.litellm_core_utils.core_helpers import normalize_drop_params as normalize_drop_params
from litellm.litellm_core_utils.provider_affinity import (
    validate_provider_affinity_header_name as validate_provider_affinity_header_name,
)

from .completion import CompletionRequest
from .embedding import EmbeddingRequest
from .generic_litellm_params import (
    _DAILY_RESET_TIME_PATTERN as _DAILY_RESET_TIME_PATTERN,
)
from .generic_litellm_params import (
    _OPAQUE_VALUE as _OPAQUE_VALUE,
)
from .generic_litellm_params import (
    _RESERVED_INIT_KEYS as _RESERVED_INIT_KEYS,
)
from .generic_litellm_params import (
    _STRICT_LITELLM_PARAMS as _STRICT_LITELLM_PARAMS,
)
from .generic_litellm_params import (
    _WIF_POINTER_FIELDS as _WIF_POINTER_FIELDS,
)
from .generic_litellm_params import (
    CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS as CONFIGURABLE_CLIENTSIDE_AUTH_PARAMS,
)
from .generic_litellm_params import (
    AllowedModelRegion as AllowedModelRegion,
)
from .generic_litellm_params import (
    BaselineRouteStamp as BaselineRouteStamp,
)
from .generic_litellm_params import (
    ConfigurableClientsideParamsCustomAuth as ConfigurableClientsideParamsCustomAuth,
)
from .generic_litellm_params import (
    CredentialLiteLLMParams as CredentialLiteLLMParams,
)
from .generic_litellm_params import (
    GenericLiteLLMParams as GenericLiteLLMParams,
)
from .generic_litellm_params import (
    LiteLLM_Params as LiteLLM_Params,
)
from .generic_litellm_params import (
    ModelAccessWindow as ModelAccessWindow,
)
from .generic_litellm_params import (
    ModelInfo as ModelInfo,
)
from .generic_litellm_params import (
    RouterErrors as RouterErrors,
)
from .generic_litellm_params import (
    RouterErrorTypes as RouterErrorTypes,
)
from .generic_litellm_params import (
    RouterRateLimitError as RouterRateLimitError,
)
from .generic_litellm_params import (
    SilentExperimentFlag as SilentExperimentFlag,
)
from .generic_litellm_params import (
    _api_key_secret_reference as _api_key_secret_reference,
)
from .generic_litellm_params import (
    _as_utc as _as_utc,
)
from .generic_litellm_params import (
    _none_when_malformed_outside_strict_validation as _none_when_malformed_outside_strict_validation,
)
from .generic_litellm_params import (
    _reject_bool_keepalive_timeout as _reject_bool_keepalive_timeout,
)
from .generic_litellm_params import (
    _StrictlyValidatedParams as _StrictlyValidatedParams,
)
from .generic_litellm_params import (
    _whole_float_as_int as _whole_float_as_int,
)
from .generic_litellm_params import (
    holds_api_key_secret_reference as holds_api_key_secret_reference,
)
from .generic_litellm_params import (
    holds_secret_pointer as holds_secret_pointer,
)
from .generic_litellm_params import (
    parse_daily_reset_time as parse_daily_reset_time,
)
from .generic_litellm_params import (
    server_owned_wif_fields_named as server_owned_wif_fields_named,
)
from .generic_litellm_params import (
    server_owned_wif_fields_present as server_owned_wif_fields_present,
)
from .generic_litellm_params import (
    server_owned_wif_fields_written as server_owned_wif_fields_written,
)
from .generic_litellm_params import (
    updateLiteLLMParams as updateLiteLLMParams,
)
from .generic_litellm_params import (
    validate_litellm_params_strictly as validate_litellm_params_strictly,
)
from .litellm_params import RoutingStrategyName
from .llms.bedrock import AwsSessionTag as AwsSessionTag
from .llms.openai import OpenAIFileObject
from .search import SearchProvider
from .utils import (
    # private alias: `from .types.router import *` would rebind a public Final in litellm/__init__.py
    API_KEY_SECRET_REFERENCE_REJECTION as _API_KEY_SECRET_REFERENCE_REJECTION,
)
from .utils import CooldownDeploymentInfo as CooldownDeploymentInfo
from .utils import CustomPricingLiteLLMParams as CustomPricingLiteLLMParams
from .utils import (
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


class FallbackSkipReason(str, enum.Enum):
    NOT_AUTHORIZED = "not_authorized"
    OVER_BUDGET = "over_budget"
    RATE_LIMITED = "rate_limited"


@dataclass(frozen=True, slots=True)
class SkippedFallbackTarget:
    target: str
    reason: FallbackSkipReason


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
    weight: int | None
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
        | Literal["chat", "embedding", "completion", "image_generation", "audio_transcription", "rerank", "moderations"]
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


class AssistantsTypedDict(TypedDict):
    custom_llm_provider: Literal["azure", "openai"]
    litellm_params: LiteLLMParamsTypedDict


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


class ModelGroupSettings(LiteLLMBaseModel):
    forward_client_headers_to_llm_api: list[str] | None = None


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


def __getattr__(name: str) -> object:
    return resolve_lazy_attribute(__name__, name)
