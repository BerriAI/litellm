from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

import litellm
from litellm.anthropic_interface.exceptions.exception_mapping_utils import AnthropicExceptionMapping
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import ProxyException
from litellm.types.token_count import TokenCountProvider, TokenCountSourceFields, TokenCountTokenizer
from litellm.types.utils import CustomHuggingfaceTokenizer, LlmProviders, TokenCountResponse

CANNOT_COUNT_MODEL_STATUSES: Final = frozenset({400, 404})
REGION_DENIED_STATUSES: Final = frozenset({401, 403})
TOKENIZER_LOAD_WAIT_SECONDS: Final = 5.0
TOKENIZER_LOAD_REUSE_SECONDS: Final = 60.0
TOKENIZER_LOAD_MAX_RUNNING: Final = 4
TOKENIZER_LOAD_MAX_WAITING: Final = DEFAULT_MAX_LRU_CACHE_SIZE
CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS: Final = 30.0
CUSTOM_TOKENIZER_LOAD_MAX_RUNNING: Final = DEFAULT_MAX_LRU_CACHE_SIZE
CUSTOM_TOKENIZER_RETRY_SECONDS: Final = 5


class _UpstreamErrorDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    message: str


class _UpstreamErrorEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    type: Literal["error"]
    error: _UpstreamErrorDetail


def _joined(message: str, hint: str) -> str:
    return f"{message.rstrip().rstrip('.')}. {hint}"


def _with_hint(message: str, hint: str) -> str:
    try:
        envelope: Final = _UpstreamErrorEnvelope.model_validate_json(message)
    except ValidationError:
        return _joined(AnthropicExceptionMapping.extract_error_message(message), hint)
    detail: Final = envelope.error.model_copy(update={"message": _joined(envelope.error.message, hint)})
    return envelope.model_copy(update={"error": detail}).model_dump_json()


@dataclass(frozen=True, slots=True)
class TokenCountModel:
    model: str
    region: str | None
    litellm_provider: TokenCountProvider | None = None
    configured: bool = False


@dataclass(frozen=True, slots=True)
class TokenCountSettings:
    framing: int | None
    count_model: TokenCountModel | None
    tokenizer: TokenCountTokenizer | None = None
    tool_framing: int | None = None
    responses_framing: int | None = None
    responses_tool_framing: int | None = None

    @property
    def frames_counts(self) -> bool:
        return any(
            framing is not None
            for framing in (self.framing, self.tool_framing, self.responses_framing, self.responses_tool_framing)
        )

    def hidden_prompt_tokens(self, carries_tools: bool, responses_api: bool) -> int:
        chat: Final = self.tool_framing if carries_tools else None
        responses: Final = self.responses_tool_framing if carries_tools else self.responses_framing
        narrower: Final = responses if responses_api else chat
        return (narrower if narrower is not None else self.framing) or 0


@dataclass(frozen=True, slots=True)
class ProviderCountFailure:
    status_code: int
    message: str
    rejected_before_provider_call: bool = False

    @property
    def cannot_count_model(self) -> bool:
        return not self.rejected_before_provider_call and self.status_code in CANNOT_COUNT_MODEL_STATUSES

    @property
    def denied_in_region(self) -> bool:
        return not self.rejected_before_provider_call and self.status_code in REGION_DENIED_STATUSES

    def with_hint(self, hint: str) -> "ProviderCountFailure":
        if self.rejected_before_provider_call:
            return self
        return replace(self, message=_with_hint(self.message, hint))

    def to_proxy_exception(self) -> ProxyException:
        return ProxyException(
            message=self.message,
            type="token_counting_error",
            param="model",
            code=self.status_code,
        )


def cost_map_entry(model: str, custom_llm_provider: str | None = None) -> Mapping[str, object]:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises bare Exception for unmapped models
        return MappingProxyType({})


def _framing(value: object) -> int | None:
    match value:
        case bool():
            return None
        case int() if value >= 0:
            return value
        case float() if value.is_integer() and value >= 0:
            return int(value)
        case _:
            return None


def _first_framing(source: Mapping[str, object], keys: tuple[str, ...]) -> int | None:
    return next((framing for framing in map(_framing, map(source.get, keys)) if framing is not None), None)


def _configured_framing(configured: Mapping[str, object], default: Mapping[str, object], *keys: str) -> int | None:
    operator_sets_one: Final = _first_framing(configured, (*keys, "token_count_framing")) is not None
    return _first_framing(configured if operator_sets_one else default, keys)


def _non_blank(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _count_provider(value: object) -> TokenCountProvider | None:
    match value:
        case "bedrock":
            return "bedrock"
        case "bedrock_mantle":
            return "bedrock_mantle"
        case "xai":
            return "xai"
        case _:
            return None


def _count_model(value: Mapping[str, object], configured: bool) -> TokenCountModel | None:
    model: Final = _non_blank(value.get("model"))
    return (
        None
        if model is None
        else TokenCountModel(
            model=model,
            region=_non_blank(value.get("region")),
            litellm_provider=_count_provider(value.get("litellm_provider"))
            or ("xai" if model.startswith(f"{LlmProviders.XAI.value}/") else None),
            configured=configured,
        )
    )


def _geography(region: str) -> str:
    return region.rsplit("-", 2)[0]


def _within_deployment_geography(
    count_model: TokenCountModel | None, deployment_region: Callable[[], str]
) -> TokenCountModel | None:
    if count_model is None or count_model.region is None:
        return count_model
    model: Final = count_model.model.removeprefix("bedrock/").removeprefix("bedrock_mantle/")
    if model.startswith("global."):
        return count_model
    if _geography(deployment_region()) == _geography(count_model.region):
        return count_model
    return replace(count_model, region=None)


def _resolved_count_model(
    configured: object, default: object, deployment_region: Callable[[], str], counts_in_deployment_region: bool
) -> TokenCountModel | None:
    configured_mapping: Final = as_str_mapping(configured)
    if configured_mapping is not None:
        return _count_model(configured_mapping, configured=True)
    default_mapping: Final = as_str_mapping(default)
    default_model: Final = None if default_mapping is None else _count_model(default_mapping, configured=False)
    if counts_in_deployment_region and default_model is not None:
        return replace(default_model, region=None)
    return _within_deployment_geography(default_model, deployment_region)


def _tokenizer(value: object) -> TokenCountTokenizer | None:
    match value:
        case "kimi_k3":
            return "kimi_k3"
        case _:
            return None


def resolve_token_count_settings(
    configured: Mapping[str, object],
    default: Mapping[str, object],
    deployment_region: Callable[[], str],
    counts_in_deployment_region: bool = False,
) -> TokenCountSettings:
    return TokenCountSettings(
        framing=_configured_framing(configured, default, "token_count_framing"),
        count_model=_resolved_count_model(
            configured.get("token_count_model"),
            default.get("token_count_model"),
            deployment_region,
            counts_in_deployment_region,
        ),
        tokenizer=_tokenizer(default.get("token_count_tokenizer")),
        tool_framing=_configured_framing(configured, default, "token_count_tool_framing"),
        responses_framing=_configured_framing(configured, default, "token_count_responses_framing"),
        responses_tool_framing=_configured_framing(
            configured,
            default,
            "token_count_responses_tool_framing",
            "token_count_responses_framing",
            "token_count_tool_framing",
        ),
    )


def _hub_repo_id(value: str) -> str:
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(value)
    return value


_HubRepoId: TypeAlias = Annotated[str, AfterValidator(_hub_repo_id)]


def _main_when_null(revision: object) -> object:
    return "main" if revision is None else revision


class _CustomTokenizerFields(BaseModel):
    model_config = ConfigDict(frozen=True)
    identifier: _HubRepoId
    revision: Annotated[str, StringConstraints(min_length=1), BeforeValidator(_main_when_null)] = "main"
    auth_token: str | None = None


_CUSTOM_TOKENIZER: Final[TypeAdapter[_HubRepoId | _CustomTokenizerFields | None]] = TypeAdapter(
    _HubRepoId | _CustomTokenizerFields | None
)


def _invalid_custom_tokenizer(model_group: str) -> ProxyException:
    return ProxyException(
        message=(
            f"model_info.custom_tokenizer of model group {model_group} must be a Hugging Face repo id such as "
            "deepseek-ai/DeepSeek-V3, or a mapping with identifier and optional revision (default main) and auth_token"
        ),
        type="internal_server_error",
        param="model",
        code=500,
    )


def custom_tokenizer_not_loaded(identifier: str, still_loading: bool) -> ProxyException:
    return ProxyException(
        message=(
            f"The custom tokenizer {identifier} in model_info.custom_tokenizer is still loading from Hugging Face, "
            "so try the count again shortly. If this keeps happening, check that the proxy can reach the hub"
            if still_loading
            else f"The custom tokenizer {identifier} in model_info.custom_tokenizer could not be loaded from Hugging "
            f"Face. A count {CUSTOM_TOKENIZER_RETRY_SECONDS} s after this failure loads it again, so check that the "
            "proxy can reach the hub and that the repo id, revision and auth_token are right"
        ),
        type="service_unavailable_error",
        param="model",
        code=503,
        headers={"Retry-After": str(CUSTOM_TOKENIZER_RETRY_SECONDS)},
    )


def configured_custom_tokenizer(value: object, model_group: str) -> CustomHuggingfaceTokenizer | ProxyException | None:
    try:
        configured: Final = _CUSTOM_TOKENIZER.validate_python(value)
    except ValidationError:
        return _invalid_custom_tokenizer(model_group)
    fields: Final = _CustomTokenizerFields(identifier=configured) if isinstance(configured, str) else configured
    return (
        None
        if fields is None
        else CustomHuggingfaceTokenizer(
            identifier=fields.identifier, revision=fields.revision, auth_token=fields.auth_token
        )
    )


def count_source_fields(response: TokenCountResponse) -> TokenCountSourceFields:
    match response.count_source:
        case None:
            return {}
        case "token_count_model":
            return {"litellm_count_source": "token_count_model", "litellm_count_model": response.model_used}
        case source:
            return {"litellm_count_source": source}
