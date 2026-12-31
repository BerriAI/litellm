import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial, reduce
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Final, TypeAlias

import httpx
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails, InitErrorDetails, to_jsonable_python
from typing_extensions import assert_never

import litellm
from litellm.constants import NATIVE_DECISIONS_RESPONSE
from litellm.cost.shared.decisions_pricing import QUERY_PRICED_DECISIONS_PROVIDERS
from litellm.cost.shared.model_resolution import cost_map_key_prices_anything
from litellm.decisions.caller_request import (
    FIELDS_OPENAI_DECISIONS_CANNOT_TAKE,
    NothingLeftAfterDrop,
    UnsupportedParams,
    caller_body,
    json_value,
    questions_translate,
    translated_questions,
    without_unmodeled_fields,
)
from litellm.decisions.google_format import GOOGLE_REQUEST_KEY, GoogleDecisionsCarry, google_carry
from litellm.litellm_core_utils.core_helpers import (
    RESPONSE_COST_HEADER,
    as_object_list,
    as_str_mapping,
    normalize_drop_params,
)
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    async_convert_url_to_base64,
    async_convert_urls_to_base64,
    convert_url_to_base64,
)
from litellm.litellm_core_utils.routing_common_utils import provider_for_generic_call
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.decisions.message_assets import fits_an_asset
from litellm.llms.base_llm.decisions.transformation import (
    BaseDecisionsConfig,
    DecisionsResponseValidationError,
    catalog_mode,
    has_file_input,
    has_json_input,
    image_media_type,
    image_param,
    input_images,
    ir_to_systemone_request,
    ir_to_systemone_response,
    raw_messages_with_images_where,
    remote_image_urls,
    systemone_request_to_ir,
    tool_output_images,
    with_images_where,
    with_inlined_images,
    with_readable_raw_prompt_cache_breakpoints,
    with_request_images_where,
    without_file_input,
    without_json_input,
    without_prompt_cache_breakpoints,
    without_raw_file_input,
    without_raw_prompt_cache_breakpoints,
)
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.gemini.decisions.transformation import GeminiDecisionsConfig
from litellm.llms.openai.decisions.transformation import (
    OpenAIDecisionsConfig,
    ir_to_openai_response,
    openai_input_to_ir,
    openai_request_to_ir,
    openai_unknown_parameter,
    with_openai_error_hint,
)
from litellm.types.decisions import (
    DecisionQuestion,
    DecisionsAsset,
    DecisionsAssetReference,
    DecisionsAssets,
    DecisionsAudio,
    DecisionsBase64Image,
    DecisionsDocument,
    DecisionsImage,
    DecisionsIRAnswer,
    DecisionsIRBoxQuestion,
    DecisionsIRMessages,
    DecisionsIRQuestion,
    DecisionsIRRefusal,
    DecisionsIRRequest,
    DecisionsIRResponse,
    DecisionsIRState,
    DecisionsJSON,
    DecisionsRequestBody,
    DecisionsResponse,
    DecisionsVideo,
    OpenAIDecisionAnswer,
    OpenAIDecisionAssistantMessage,
    OpenAIDecisionConversationItem,
    OpenAIDecisionInput,
    OpenAIDecisionInputMessage,
    OpenAIDecisionPromptCacheOptions,
    OpenAIDecisionPromptCacheOptionsFields,
    OpenAIDecisionQuestion,
    OpenAIDecisionRequestBody,
    OpenAIDecisionResponse,
    OpenAIRefusalAnswer,
    UnsupportedDecisionsRequest,
)
from litellm.types.llms.openai import ChatCompletionUserMessage
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    LlmProviders,
    ProviderSpecificHeader,
    is_decisions_model_mode,
    normalize_legacy_decisions_mode,
)
from litellm.utils import ProviderConfigManager, get_model_cost_key

SystemOneQuestions: TypeAlias = Mapping[str, DecisionQuestion | Mapping[str, object]]
OpenAIDecisionQuestions: TypeAlias = Sequence[OpenAIDecisionQuestion | Mapping[str, object]]
DecisionsImages: TypeAlias = Sequence[str | DecisionsBase64Image | Mapping[str, object]]
DecisionsAssetEntries: TypeAlias = Mapping[str, DecisionsAsset | Mapping[str, object]]
DecisionsAudioClips: TypeAlias = Sequence[DecisionsAudio | Mapping[str, object]]
DecisionsVideoClips: TypeAlias = Sequence[DecisionsVideo | Mapping[str, object]]
DecisionsDocumentInputs: TypeAlias = Sequence[DecisionsDocument | Mapping[str, object]]
DecisionsPromptCacheOptions: TypeAlias = OpenAIDecisionPromptCacheOptions | Mapping[str, object]
DecisionsRequestFormat: TypeAlias = DecisionsRequestBody | OpenAIDecisionRequestBody

_SYSTEMONE_REQUEST_ADAPTER: Final[TypeAdapter[DecisionsRequestBody]] = TypeAdapter(DecisionsRequestBody)
_OPENAI_REQUEST_ADAPTER: Final[TypeAdapter[OpenAIDecisionRequestBody]] = TypeAdapter(OpenAIDecisionRequestBody)
_OPENAI_INPUT_ADAPTER: Final[TypeAdapter[OpenAIDecisionInput]] = TypeAdapter(
    OpenAIDecisionInput, config=ConfigDict(title="input")
)
_SAFETY_IDENTIFIER_ADAPTER: Final[TypeAdapter[str | None]] = TypeAdapter(
    str | None, config=ConfigDict(title="safety_identifier")
)
_OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH: Final = 64
_OpenAIPromptCacheKey: TypeAlias = Annotated[str, Field(max_length=_OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH)]
_PROMPT_CACHE_KEY_ADAPTER: Final[TypeAdapter[str | None]] = TypeAdapter(_OpenAIPromptCacheKey | None)
_PROMPT_CACHE_OPTIONS_ADAPTER: Final[TypeAdapter[OpenAIDecisionPromptCacheOptionsFields]] = TypeAdapter(
    OpenAIDecisionPromptCacheOptionsFields
)
_PROMPT_CACHE_OPTION_ENTRIES_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_IMAGES_ADAPTER: Final[TypeAdapter[tuple[DecisionsImage, ...] | None]] = TypeAdapter(
    tuple[DecisionsImage, ...] | None, config=ConfigDict(title="images")
)
_DOCUMENTS_ADAPTER: Final[TypeAdapter[tuple[DecisionsDocument, ...]]] = TypeAdapter(tuple[DecisionsDocument, ...])


def _without_surrounding_whitespace(value: str) -> str:
    return value.strip(" \t")


_HeaderName: TypeAlias = Annotated[str, Field(pattern=r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")]
_HeaderValue: TypeAlias = Annotated[
    str, Field(pattern=r"^[\t\x20-\x7e]*$"), AfterValidator(_without_surrounding_whitespace)
]
_EXTRA_HEADERS_ADAPTER: Final[TypeAdapter[Mapping[str, str] | None]] = TypeAdapter(
    Mapping[_HeaderName, _HeaderValue] | None,
    config=ConfigDict(title="extra_headers", hide_input_in_errors=True),
)
_HEADER_ADAPTER: Final[TypeAdapter[tuple[str, str]]] = TypeAdapter(tuple[_HeaderName, _HeaderValue])
_PROVIDER_SPECIFIC_HEADER_ADAPTER: Final[
    TypeAdapter[ProviderSpecificHeader | tuple[ProviderSpecificHeader, ...] | None]
] = TypeAdapter(ProviderSpecificHeader | tuple[ProviderSpecificHeader, ...] | None)
_HANDLER: Final = BaseLLMHTTPHandler()
_NATIVE_PROVIDERS: Final = frozenset((LlmProviders.OPENAI.value, LlmProviders.AZURE.value))
_FIELDS_REFUSED_EVEN_EMPTY: Final = frozenset(("stream", "tools"))
_BASE64_MARKER: Final = ";base64,"


_IMAGE_ADAPTER: Final[TypeAdapter[DecisionsImage]] = TypeAdapter(DecisionsImage, config=ConfigDict(title="images"))
_IMAGE_ENTRIES_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_ASSETS_ADAPTER: Final[TypeAdapter[DecisionsAssets | None]] = TypeAdapter(
    DecisionsAssets | None, config=ConfigDict(title="assets")
)
_ASSET_ENTRY_ADAPTER: Final[TypeAdapter[tuple[DecisionsAssetReference, DecisionsAsset]]] = TypeAdapter(
    tuple[DecisionsAssetReference, DecisionsAsset]
)
_ASSET_ENTRIES_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_HEADER_ENTRIES_ADAPTER: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])


def _valid_image(image: object) -> DecisionsImage | None:
    try:
        return _IMAGE_ADAPTER.validate_python(image)
    except ValidationError:
        return None


def _valid_prompt_cache_key(prompt_cache_key: object) -> str | None:
    try:
        return _PROMPT_CACHE_KEY_ADAPTER.validate_python(prompt_cache_key)
    except ValidationError:
        return None


def _prompt_cache_option_entries(prompt_cache_options: object) -> Mapping[str, object]:
    if isinstance(prompt_cache_options, OpenAIDecisionPromptCacheOptions):
        return prompt_cache_options.model_dump(exclude_none=True)
    try:
        return _PROMPT_CACHE_OPTION_ENTRIES_ADAPTER.validate_python(prompt_cache_options)
    except ValidationError:
        return {}


def _is_valid_prompt_cache_option(name: str, value: object) -> bool:
    try:
        return name in _PROMPT_CACHE_OPTIONS_ADAPTER.validate_python({name: value})
    except ValidationError:
        return False


def _valid_prompt_cache_options(prompt_cache_options: object) -> OpenAIDecisionPromptCacheOptionsFields | None:
    valid: Final = {
        name: value
        for name, value in _prompt_cache_option_entries(prompt_cache_options).items()
        if _is_valid_prompt_cache_option(name, value)
    }
    return _PROMPT_CACHE_OPTIONS_ADAPTER.validate_python(valid) if valid else None


def _image_entries(images: object) -> tuple[object, ...]:
    try:
        return _IMAGE_ENTRIES_ADAPTER.validate_python(images)
    except ValidationError:
        return ()


def _is_well_formed_image(image: DecisionsImage) -> bool:
    return _valid_image(image) is not None


def _no_image(_image: DecisionsImage) -> bool:
    return False


def _valid_asset(entry: tuple[str, object]) -> tuple[str, DecisionsAsset] | None:
    try:
        return _ASSET_ENTRY_ADAPTER.validate_python(entry)
    except ValidationError:
        return None


def _asset_entries(assets: object) -> Mapping[str, object]:
    try:
        return _ASSET_ENTRIES_ADAPTER.validate_python(assets)
    except ValidationError:
        return MappingProxyType({})


def _request_assets(assets: object, drops_params: bool) -> Mapping[str, DecisionsAsset] | None:
    if not drops_params:
        return _ASSETS_ADAPTER.validate_python(assets)
    valid: Final = MappingProxyType(
        dict(entry for entry in map(_valid_asset, _asset_entries(assets).items()) if entry is not None)
    )
    return valid or None


def _request_input(decision_input: object, *, keeps_breakpoints: bool, drops_params: bool) -> object:
    if not keeps_breakpoints:
        return without_raw_prompt_cache_breakpoints(decision_input)
    if drops_params:
        return with_readable_raw_prompt_cache_breakpoints(decision_input)
    return decision_input


def _request_images(images: object, drops_params: bool) -> tuple[DecisionsImage, ...]:
    if not drops_params:
        return _IMAGES_ADAPTER.validate_python(images) or ()
    return tuple(image for image in map(_valid_image, _image_entries(images)) if image is not None)


@dataclass(frozen=True, slots=True)
class SystemOneRequestFields:
    state: DecisionsJSON | None
    questions: SystemOneQuestions | None
    images: object = None
    assets: object = None
    audio: DecisionsAudioClips | None = None
    videos: DecisionsVideoClips | None = None
    documents: DecisionsDocumentInputs | None = None

    def validate(self, *, safety_identifier: str | None, drops_params: bool) -> DecisionsRequestBody:
        return _SYSTEMONE_REQUEST_ADAPTER.validate_python(
            {
                "state": self.state,
                "questions": self.questions,
                "images": _request_images(self.images, drops_params) or None,
                "assets": _request_assets(self.assets, drops_params),
                "audio": self.audio,
                "videos": self.videos,
                "documents": self.documents,
            }
        )


@dataclass(frozen=True, slots=True)
class OpenAIDecisionRequestFields:
    input: OpenAIDecisionInput | None
    questions: object
    audio: DecisionsAudioClips | None = None
    videos: DecisionsVideoClips | None = None
    documents: DecisionsDocumentInputs | None = None
    prompt_cache_key: str | None = None
    prompt_cache_options: DecisionsPromptCacheOptions | None = None
    assets: object = None
    keeps_prompt_cache_breakpoints: bool = True

    def validate(self, *, safety_identifier: str | None, drops_params: bool) -> OpenAIDecisionRequestBody:
        return _OPENAI_REQUEST_ADAPTER.validate_python(
            {
                "input": _request_input(
                    self.input, keeps_breakpoints=self.keeps_prompt_cache_breakpoints, drops_params=drops_params
                ),
                "questions": self.questions,
                "safety_identifier": safety_identifier,
                "audio": self.audio,
                "videos": self.videos,
                "documents": self.documents,
                "prompt_cache_key": (
                    _valid_prompt_cache_key(self.prompt_cache_key) if drops_params else self.prompt_cache_key
                ),
                "prompt_cache_options": (
                    _valid_prompt_cache_options(self.prompt_cache_options)
                    if drops_params
                    else self.prompt_cache_options
                ),
            }
        )


RequestFields: TypeAlias = SystemOneRequestFields | OpenAIDecisionRequestFields


@dataclass(frozen=True, slots=True)
class _UnsentGoogleFields:
    names: tuple[str, ...]
    changed_by_hook: bool


def _sent_systemone_fields(fields: SystemOneRequestFields) -> Mapping[str, object]:
    media: Final = (
        ("images", fields.images),
        ("audio", fields.audio),
        ("videos", fields.videos),
        ("documents", fields.documents),
    )
    return {
        "state": fields.state,
        "questions": fields.questions,
        **{name: value for name, value in media if value},
    }


def _google_body(
    carried: GoogleDecisionsCarry, kwargs: Mapping[str, object]
) -> Mapping[str, object] | _UnsentGoogleFields:
    if not carried.non_http_uris:
        return carried.body
    if _drops_params(kwargs):
        return carried.body_without_non_http_uris
    return _UnsentGoogleFields(carried.non_http_uris, changed_by_hook=False)


def _google_request(
    sent: RequestFields,
    provider_config: BaseDecisionsConfig,
    sends_caller_request: bool,
    carried: GoogleDecisionsCarry | None,
    kwargs: Mapping[str, object],
) -> Mapping[str, object] | _UnsentGoogleFields | None:
    if carried is None or not isinstance(sent, SystemOneRequestFields):
        return None
    if (
        provider_config.takes_google_requests
        and sends_caller_request
        and _sent_systemone_fields(sent) == carried.systemone_fields
    ):
        return _google_body(carried, kwargs)
    if carried.unsupported and not _drops_params(kwargs):
        return _UnsentGoogleFields(carried.unsupported, changed_by_hook=provider_config.takes_google_requests)
    return None


def _unsent_reason(unsent: _UnsentGoogleFields, provider: str, model: str) -> str:
    if unsent.changed_by_hook:
        return (
            f"A proxy hook changed this request, so the proxy has to translate it for {provider}, "
            f"and the translation cannot carry {list(unsent.names)}, for model={model}."
        )
    return f"The proxy cannot send {list(unsent.names)} to {provider} for model={model}."


def _dropped_request_image_positions(fields: RequestFields, drops_params: bool) -> frozenset[int]:
    match fields:
        case SystemOneRequestFields() if drops_params:
            return frozenset(
                position
                for position, image in enumerate(_image_entries(fields.images), start=1)
                if _valid_image(image) is None
            )
        case _:
            return frozenset()


@dataclass(frozen=True, slots=True, repr=False)
class DecisionsCall:
    model: str
    requested_model: str
    custom_llm_provider: str
    provider_config: BaseDecisionsConfig
    request: DecisionsRequestFormat
    ir_request: DecisionsIRRequest
    api_base: str
    api_key: str | None = field(repr=False)
    logging_obj: LiteLLMLoggingObj | None
    headers: Mapping[str, str]
    timeout: float | httpx.Timeout | None
    litellm_params: Mapping[str, object] = field(repr=False)
    caller_questions: tuple[DecisionsIRQuestion, ...]


@dataclass(frozen=True, slots=True)
class DroppedQuestion:
    position: int
    name: str | None


@dataclass(frozen=True, slots=True, repr=False)
class NativeOpenAIDecisionsCall:
    model: str
    requested_model: str
    custom_llm_provider: str
    provider_config: OpenAIDecisionsConfig
    body: Mapping[str, object]
    dropped_questions: tuple[DroppedQuestion, ...]
    api_base: str
    api_key: str | None = field(repr=False)
    logging_obj: LiteLLMLoggingObj | None
    headers: Mapping[str, str]
    timeout: float | httpx.Timeout | None
    litellm_params: Mapping[str, object] = field(repr=False)


def supported_decisions_providers() -> tuple[str, ...]:
    return tuple(
        provider.value
        for provider in LlmProviders
        if ProviderConfigManager.get_provider_decisions_config(model="", provider=provider) is not None
    )


def _decisions_provider_config(model: str, custom_llm_provider: str) -> BaseDecisionsConfig | None:
    provider: Final = next((member for member in LlmProviders if member.value == custom_llm_provider), None)
    if provider is None:
        return ProviderConfigManager.get_custom_provider_decisions_config(model, custom_llm_provider)
    return ProviderConfigManager.get_provider_decisions_config(model, provider)


def _connection_check_config(model: str, custom_llm_provider: str) -> BaseDecisionsConfig | None:
    """The config for a deployment or request model that still carries its provider prefix.

    A plugin's `decisions_config` takes the model as the call sends it upstream, without the prefix.
    """
    if any(member.value == custom_llm_provider for member in LlmProviders):
        return _decisions_provider_config(model, custom_llm_provider)
    return _decisions_provider_config(model.removeprefix(f"{custom_llm_provider}/"), custom_llm_provider)


def get_decisions_provider_config(model: str, custom_llm_provider: str) -> BaseDecisionsConfig:
    provider_config: Final = _decisions_provider_config(model, custom_llm_provider)
    if provider_config is None:
        supported: Final = supported_decisions_providers()
        raise litellm.BadRequestError(
            message=(
                f"'{model}' is not a Decisions model on '{custom_llm_provider}'"
                if custom_llm_provider in supported
                else f"Unknown Decisions provider '{custom_llm_provider}'. Supported providers: {', '.join(supported)}"
            ),
            model=model,
            llm_provider=custom_llm_provider,
        )
    return provider_config


def validate_router_connection(model: str, provider: str | None, request: Mapping[str, object]) -> None:
    api_base: Final = request.get("api_base") or request.get("base_url")
    if provider is None or not isinstance(api_base, str) or not api_base:
        return
    api_key: Final = request.get("api_key")
    provider_config: Final = _connection_check_config(model, provider) or get_decisions_provider_config(model, provider)
    try:
        provider_config.validate_client_connection(api_base, api_key if isinstance(api_key, str) else None)
    except ValueError as error:
        raise litellm.BadRequestError(message=str(error), model=model, llm_provider=provider) from error


@cache
def _provider_request_fields() -> tuple[str, ...]:
    return tuple(
        sorted(
            frozenset(
                chain.from_iterable(
                    get_decisions_provider_config("", provider).provider_request_fields
                    for provider in supported_decisions_providers()
                )
            )
        )
    )


def _sent_provider_fields(kwargs: Mapping[str, object], names: Sequence[str]) -> Mapping[str, object]:
    return MappingProxyType({name: kwargs[name] for name in names if kwargs.get(name) is not None})


def _split_provider_documents(
    fields: SystemOneRequestFields | OpenAIDecisionRequestFields,
    provider_config: BaseDecisionsConfig,
    *,
    takes_pdf: bool,
) -> tuple[SystemOneRequestFields | OpenAIDecisionRequestFields, Mapping[str, object]]:
    if fields.documents is None or "documents" not in provider_config.provider_request_fields:
        return fields, MappingProxyType({})
    if not takes_pdf:
        return replace(fields, documents=None), MappingProxyType({"documents": fields.documents})
    try:
        _DOCUMENTS_ADAPTER.validate_python(fields.documents)
    except ValidationError:
        return replace(fields, documents=None), MappingProxyType({"documents": fields.documents})
    return fields, MappingProxyType({})


class _UserConfigDeployment(BaseModel):
    model_config = ConfigDict(frozen=True)
    model_name: str | None = None
    litellm_params: Mapping[str, object] = Field(default_factory=dict)


class _UserConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")
    model_list: tuple[Mapping[str, object], ...] = ()
    default_litellm_params: Mapping[str, object] = Field(default_factory=dict)


def user_config_for_decisions(user_config: object, model: object) -> Mapping[str, object]:
    """The user_config without the deployments whose api_base would get the proxy's credentials, refusing the request
    when only such deployments carry the model name it asks for."""
    try:
        config: Final = _UserConfig.model_validate(user_config)
        deployments: Final = tuple(map(_UserConfigDeployment.model_validate, config.model_list))
    except ValidationError as error:
        raise litellm.BadRequestError(message=f"Invalid user_config: {error}", model="", llm_provider="") from error
    refusals: Final = tuple(
        _connection_refusal(MappingProxyType({**config.default_litellm_params, **deployment.litellm_params}))
        for deployment in deployments
    )
    kept_names: Final = frozenset(
        deployment.model_name for deployment, refusal in zip(deployments, refusals) if refusal is None
    )
    refused_for_model: Final = next(
        (refusal for deployment, refusal in zip(deployments, refusals) if refusal and deployment.model_name == model),
        None,
    )
    if refused_for_model is not None and model not in kept_names:
        raise refused_for_model
    return MappingProxyType(
        {
            **config.model_dump(exclude_unset=True),
            "model_list": [entry for entry, refusal in zip(config.model_list, refusals) if refusal is None],
        }
    )


def _connection_refusal(litellm_params: Mapping[str, object]) -> litellm.BadRequestError | None:
    try:
        _validate_deployment_connection(litellm_params)
    except litellm.BadRequestError as error:
        return error
    return None


def _validate_deployment_connection(litellm_params: Mapping[str, object]) -> None:
    model: Final = litellm_params.get("model")
    provider: Final = provider_for_generic_call(litellm_params)
    if not isinstance(model, str) or provider is None or _connection_check_config(model, provider) is None:
        return
    validate_router_connection(model, provider, litellm_params)


def _ir_request(
    request: DecisionsRequestFormat,
    safety_identifier: str | None,
    drop_params: bool,
    dropped_image_positions: frozenset[int],
    provider_fields: Mapping[str, object],
) -> DecisionsIRRequest:
    match request:
        case DecisionsRequestBody():
            return replace(
                systemone_request_to_ir(request),
                safety_identifier=safety_identifier,
                drop_params=drop_params,
                dropped_image_positions=dropped_image_positions,
                provider_fields=provider_fields,
            )
        case OpenAIDecisionRequestBody():
            return replace(
                openai_request_to_ir(request),
                drop_params=drop_params,
                dropped_image_positions=dropped_image_positions,
                provider_fields=provider_fields,
            )
        case _:
            assert_never(request)


def _caller_drops_params(kwargs: Mapping[str, object]) -> bool:
    return normalize_drop_params(kwargs.get("drop_params")) is True


def _drops_params(kwargs: Mapping[str, object]) -> bool:
    return litellm.drop_params is True or _caller_drops_params(kwargs)


def _request_safety_identifier(
    safety_identifier: object, provider_config: BaseDecisionsConfig, kwargs: Mapping[str, object]
) -> str | None:
    if not _drops_params(kwargs):
        return _SAFETY_IDENTIFIER_ADAPTER.validate_python(safety_identifier)
    if not isinstance(safety_identifier, str) or not provider_config.supports_safety_identifier:
        return None
    max_length: Final = provider_config.safety_identifier_max_length
    return safety_identifier if max_length is None or len(safety_identifier) <= max_length else None


def _bool_or_none(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


_DeploymentFlag: TypeAlias = Annotated[bool | None, BeforeValidator(_bool_or_none)]


class _DeploymentCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    mode: Annotated[str | None, BeforeValidator(_str_or_none)] = None
    supports_box_questions: _DeploymentFlag = None
    supports_audio_input: _DeploymentFlag = None
    supports_video_input: _DeploymentFlag = None
    supports_pdf_input: _DeploymentFlag = None

    def decisions_media_flag(self, flag: bool | None, model: str, custom_llm_provider: str) -> bool | None:
        if flag is None:
            return None
        mode: Final = self.mode if self.mode is not None else catalog_mode(model, custom_llm_provider)
        return flag if mode is None or is_decisions_model_mode(normalize_legacy_decisions_mode(mode)) else None


@dataclass(frozen=True, slots=True)
class _ResolvedSupport:
    box_questions: bool
    audio: bool
    videos: bool
    pdf: bool


def _takes_audio(
    provider_config: BaseDecisionsConfig, model: str, custom_llm_provider: str, deployment: _DeploymentCapabilities
) -> bool:
    return provider_config.supports_audio_input(
        model,
        custom_llm_provider,
        deployment.decisions_media_flag(deployment.supports_audio_input, model, custom_llm_provider),
    )


def _takes_videos(
    provider_config: BaseDecisionsConfig, model: str, custom_llm_provider: str, deployment: _DeploymentCapabilities
) -> bool:
    return provider_config.supports_video_input(
        model,
        custom_llm_provider,
        deployment.decisions_media_flag(deployment.supports_video_input, model, custom_llm_provider),
    )


def _takes_pdf(
    provider_config: BaseDecisionsConfig, model: str, custom_llm_provider: str, deployment: _DeploymentCapabilities
) -> bool:
    return provider_config.supports_pdf_input(
        model,
        custom_llm_provider,
        deployment.decisions_media_flag(deployment.supports_pdf_input, model, custom_llm_provider),
    )


def deployment_refuses_media(
    model: str,
    custom_llm_provider: str,
    model_info: Mapping[str, object],
    call_kwargs: Mapping[str, object],
    *,
    audio: bool,
    videos: bool,
    documents: bool = False,
    decision_input: DecisionsIRState | DecisionsIRMessages | None,
) -> bool:
    json_input: Final = decision_input is not None and has_json_input(decision_input)
    file_input: Final = decision_input is not None and has_file_input(decision_input)
    drops_params: Final = _drops_params(call_kwargs)
    translates: Final = custom_llm_provider not in _NATIVE_PROVIDERS
    if translates and _refuses_questions(call_kwargs, drops_params):
        return True
    untranslated: Final = translates and decision_input is not None and bool(_untranslated_names(decision_input))
    input_parts_to_check: Final = json_input or file_input or untranslated
    if drops_params and not input_parts_to_check:
        return False
    provider_config: Final = get_decisions_provider_config(model, custom_llm_provider)
    canonical_model: Final = provider_config.canonical_model(model)
    deployment: Final = _DeploymentCapabilities.model_validate(model_info)
    takes_audio: Final = audio and _takes_audio(provider_config, canonical_model, custom_llm_provider, deployment)
    takes_videos: Final = videos and _takes_videos(provider_config, canonical_model, custom_llm_provider, deployment)
    takes_pdf: Final = _takes_pdf(provider_config, canonical_model, custom_llm_provider, deployment)
    takes_documents: Final = takes_pdf or "documents" in provider_config.provider_request_fields
    if drops_params and decision_input is not None:
        headers: Final = decisions_outbound_headers(call_kwargs.get("extra_headers"), custom_llm_provider, call_kwargs)
        return _leaves_no_input(
            _with_images_surely_kept(
                _supported_input(decision_input, provider_config, headers, supports_pdf=takes_pdf), provider_config
            ),
            has_top_level_media=takes_audio or takes_videos or (documents and takes_documents),
        )
    return (
        (audio and not takes_audio)
        or (videos and not takes_videos)
        or (documents and not takes_documents)
        or (file_input and not takes_pdf)
        or (json_input and not provider_config.supports_json_input)
        or untranslated
    )


def _refuses_questions(call_kwargs: Mapping[str, object], drops_params: bool) -> bool:
    questions: Final = call_kwargs.get("questions")
    return questions is not None and "state" not in call_kwargs and not questions_translate(questions, drops_params)


def routed_decision_input(request_input: object) -> DecisionsIRState | DecisionsIRMessages | None:
    try:
        return openai_input_to_ir(
            _OPENAI_INPUT_ADAPTER.validate_python(without_raw_prompt_cache_breakpoints(request_input))
        )
    except ValidationError:
        return None


def _resolved_support(
    provider_config: BaseDecisionsConfig,
    model: str,
    custom_llm_provider: str,
    headers: Mapping[str, str],
    kwargs: Mapping[str, object],
    fields: RequestFields,
) -> _ResolvedSupport:
    deployment: Final = _DeploymentCapabilities.model_validate(kwargs.get("model_info") or {})
    return _ResolvedSupport(
        box_questions=provider_config.supports_box_questions(
            model, custom_llm_provider, headers, deployment.supports_box_questions
        ),
        audio=bool(fields.audio) and _takes_audio(provider_config, model, custom_llm_provider, deployment),
        videos=bool(fields.videos) and _takes_videos(provider_config, model, custom_llm_provider, deployment),
        pdf=_takes_pdf(provider_config, model, custom_llm_provider, deployment),
    )


def _fields_without_unsupported_media(
    fields: RequestFields, support: _ResolvedSupport, kwargs: Mapping[str, object]
) -> RequestFields:
    if not _drops_params(kwargs):
        return fields
    return replace(
        fields,
        audio=fields.audio if support.audio else None,
        videos=fields.videos if support.videos else None,
        documents=fields.documents if support.pdf else None,
    )


def _fields_without_unsupported_breakpoints(
    fields: RequestFields, provider_config: BaseDecisionsConfig
) -> RequestFields:
    match fields:
        case OpenAIDecisionRequestFields() if not provider_config.supports_prompt_cache:
            return replace(fields, keeps_prompt_cache_breakpoints=False)
        case _:
            return fields


def _without_unsupported_breakpoints(
    ir_request: DecisionsIRRequest, provider_config: BaseDecisionsConfig
) -> DecisionsIRRequest:
    if provider_config.supports_prompt_cache:
        return ir_request
    return replace(ir_request, input=without_prompt_cache_breakpoints(ir_request.input))


@dataclass(frozen=True, slots=True)
class _MalformedImages:
    count: int


def _unsupported_params(
    ir_request: DecisionsIRRequest,
    provider_config: BaseDecisionsConfig,
    headers: Mapping[str, str],
    support: _ResolvedSupport,
) -> tuple[str, ...]:
    refuses_safety_identifier: Final = (
        ir_request.safety_identifier is not None and not provider_config.supports_safety_identifier
    )
    refused_image_param: Final = (
        None if provider_config.supports_images_in(ir_request.input, headers) else image_param(ir_request.input)
    )
    refuses_assets: Final = bool(ir_request.assets) and not provider_config.supports_assets(headers)
    refuses_box_questions: Final = _has_box_question(ir_request.questions) and not support.box_questions
    refuses_audio: Final = bool(ir_request.audio) and not support.audio
    refuses_videos: Final = bool(ir_request.videos) and not support.videos
    refuses_documents: Final = bool(ir_request.documents) and not support.pdf
    refuses_file_input: Final = has_file_input(ir_request.input) and not support.pdf
    refuses_developer_and_system_messages: Final = (
        _has_developer_or_system_message(ir_request.input)
        and not provider_config.supports_developer_and_system_messages
    )
    refuses_prompt_cache_key: Final = (
        ir_request.prompt_cache_key is not None and not provider_config.supports_prompt_cache
    )
    refuses_prompt_cache_options: Final = (
        ir_request.prompt_cache_options is not None and not provider_config.supports_prompt_cache
    )
    refuses_json_input: Final = has_json_input(ir_request.input) and not provider_config.supports_json_input
    return (
        *(("safety_identifier",) if refuses_safety_identifier else ()),
        *(() if refused_image_param is None else (refused_image_param,)),
        *(("assets",) if refuses_assets else ()),
        *(("box questions",) if refuses_box_questions else ()),
        *(("audio",) if refuses_audio else ()),
        *(("videos",) if refuses_videos else ()),
        *(("documents",) if refuses_documents else ()),
        *(("input_file",) if refuses_file_input else ()),
        *(("developer and system messages",) if refuses_developer_and_system_messages else ()),
        *(("prompt_cache_key",) if refuses_prompt_cache_key else ()),
        *(("prompt_cache_options",) if refuses_prompt_cache_options else ()),
        *(("input_json",) if refuses_json_input else ()),
        *_untranslated_names(ir_request.input),
    )


def _untranslated_name(item: OpenAIDecisionConversationItem) -> str:
    return "assistant messages" if isinstance(item, OpenAIDecisionAssistantMessage) else item.type


def _untranslated_names(decision_input: DecisionsIRState | DecisionsIRMessages) -> tuple[str, ...]:
    if isinstance(decision_input, DecisionsIRState):
        return ()
    return tuple(dict.fromkeys(map(_untranslated_name, decision_input.untranslated)))


def _has_box_question(questions: Sequence[DecisionsIRQuestion]) -> bool:
    return any(isinstance(question, DecisionsIRBoxQuestion) for question in questions)


def _is_not_box_question(question: DecisionsIRQuestion) -> bool:
    return not isinstance(question, DecisionsIRBoxQuestion)


def _is_user_message(message: OpenAIDecisionInputMessage) -> bool:
    return message.role == "user"


def _has_developer_or_system_message(decision_input: DecisionsIRState | DecisionsIRMessages) -> bool:
    return isinstance(decision_input, DecisionsIRMessages) and not all(map(_is_user_message, decision_input.messages))


def _supported_messages(
    decision_input: DecisionsIRState | DecisionsIRMessages, provider_config: BaseDecisionsConfig
) -> DecisionsIRState | DecisionsIRMessages:
    if isinstance(decision_input, DecisionsIRState):
        return decision_input
    if provider_config.supports_developer_and_system_messages:
        return DecisionsIRMessages(messages=decision_input.messages)
    return DecisionsIRMessages(messages=tuple(filter(_is_user_message, decision_input.messages)))


def _supported_input(
    decision_input: DecisionsIRState | DecisionsIRMessages,
    provider_config: BaseDecisionsConfig,
    headers: Mapping[str, str],
    *,
    supports_pdf: bool,
) -> DecisionsIRState | DecisionsIRMessages:
    supported_messages: Final = _supported_messages(decision_input, provider_config)
    without_unsupported_json: Final = (
        supported_messages if provider_config.supports_json_input else without_json_input(supported_messages)
    )
    supported_input: Final = without_unsupported_json if supports_pdf else without_file_input(without_unsupported_json)
    if provider_config.supports_images_in(supported_input, headers):
        return supported_input
    return with_images_where(supported_input, _no_image)


def _without_unsupported_params(
    ir_request: DecisionsIRRequest,
    provider_config: BaseDecisionsConfig,
    headers: Mapping[str, str],
    support: _ResolvedSupport,
) -> DecisionsIRRequest:
    return replace(
        ir_request,
        input=_supported_input(ir_request.input, provider_config, headers, supports_pdf=support.pdf),
        safety_identifier=ir_request.safety_identifier if provider_config.supports_safety_identifier else None,
        prompt_cache_key=ir_request.prompt_cache_key if provider_config.supports_prompt_cache else None,
        prompt_cache_options=ir_request.prompt_cache_options if provider_config.supports_prompt_cache else None,
        assets=ir_request.assets if provider_config.supports_assets(headers) else MappingProxyType({}),
        questions=(
            ir_request.questions if support.box_questions else tuple(filter(_is_not_box_question, ir_request.questions))
        ),
    )


def _leaves_no_input(
    decision_input: DecisionsIRState | DecisionsIRMessages, *, has_top_level_media: bool = False
) -> bool:
    return isinstance(decision_input, DecisionsIRMessages) and not decision_input.messages and not has_top_level_media


def _malformed_image_count(images: Sequence[DecisionsImage]) -> int:
    return sum(1 for image in images if not _is_well_formed_image(image))


def _without_malformed_images(
    ir_request: DecisionsIRRequest, drops_params: bool
) -> DecisionsIRRequest | _MalformedImages:
    malformed: Final = _malformed_image_count(input_images(ir_request.input))
    if not malformed:
        return ir_request
    well_formed: Final = with_request_images_where(ir_request, _is_well_formed_image)
    if not drops_params or _leaves_no_input(
        well_formed.input, has_top_level_media=bool(well_formed.audio or well_formed.videos or well_formed.documents)
    ):
        return _MalformedImages(count=malformed)
    return well_formed


def _provider_ir_request(
    ir_request: DecisionsIRRequest,
    *,
    provider_config: BaseDecisionsConfig,
    headers: Mapping[str, str],
    support: _ResolvedSupport,
    kwargs: Mapping[str, object],
) -> DecisionsIRRequest | UnsupportedParams | NothingLeftAfterDrop:
    unsupported: Final = _unsupported_params(ir_request, provider_config, headers, support)
    if not unsupported:
        return ir_request
    if not _drops_params(kwargs):
        return UnsupportedParams(names=unsupported)
    supported: Final = _without_unsupported_params(ir_request, provider_config, headers, support)
    if _leaves_no_input(
        supported.input, has_top_level_media=bool(supported.audio or supported.videos or supported.documents)
    ):
        return NothingLeftAfterDrop(names=unsupported, missing="input to decide on")
    if not supported.questions:
        return NothingLeftAfterDrop(names=unsupported, missing="questions to answer")
    return supported


def _valid_header(entry: tuple[object, object]) -> tuple[str, str] | None:
    try:
        return _HEADER_ADAPTER.validate_python(entry)
    except ValidationError:
        return None


def _header_entries(extra_headers: object) -> Mapping[object, object]:
    try:
        return _HEADER_ENTRIES_ADAPTER.validate_python(extra_headers)
    except ValidationError:
        return MappingProxyType({})


_HEADER_LABEL_END: Final = re.compile(r"[\s:]")


def _header_label(name: str | int) -> str:
    return _HEADER_LABEL_END.split(str(name), maxsplit=1)[0]


def _without_full_header_name(detail: ErrorDetails) -> InitErrorDetails:
    loc: Final = detail["loc"]
    return InitErrorDetails(
        type=detail["type"],
        loc=(_header_label(loc[0]), *loc[1:]) if loc else loc,
        input=None,
        ctx=detail.get("ctx", {}),
    )


def _strict_extra_headers(extra_headers: object) -> Mapping[str, str]:
    try:
        return _EXTRA_HEADERS_ADAPTER.validate_python(extra_headers) or MappingProxyType({})
    except ValidationError as error:
        raise ValidationError.from_exception_data(
            error.title, [_without_full_header_name(detail) for detail in error.errors()], hide_input=True
        ) from None


def _request_extra_headers(extra_headers: object, drops_params: bool) -> Mapping[str, str]:
    if not extra_headers:
        return MappingProxyType({})
    if not drops_params:
        return _strict_extra_headers(extra_headers)
    return MappingProxyType(
        dict(header for header in map(_valid_header, _header_entries(extra_headers).items()) if header is not None)
    )


def decisions_outbound_headers(
    extra_headers: object, custom_llm_provider: str, kwargs: Mapping[str, object]
) -> Mapping[str, str]:
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=_PROVIDER_SPECIFIC_HEADER_ADAPTER.validate_python(
            kwargs.get("provider_specific_header")
        ),
        custom_llm_provider=custom_llm_provider,
    )
    return MappingProxyType({**_request_extra_headers(extra_headers, _drops_params(kwargs)), **forwarded})


_LOGGED_FIELDS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _jsonable_fallback(value: object) -> object:
    return dict(_LOGGED_FIELDS_ADAPTER.validate_python(value)) if isinstance(value, Mapping) else str(value)


def _jsonable_fields(fields: object) -> Mapping[str, object]:
    return _LOGGED_FIELDS_ADAPTER.validate_python(
        to_jsonable_python(fields, fallback=_jsonable_fallback, bytes_mode="base64")
    )


def _logged_request_message(caller_request: object, provider_fields: Mapping[str, object]) -> ChatCompletionUserMessage:
    caller_fields: Final = {**_jsonable_fields(caller_request), **_jsonable_fields(dict(provider_fields))}
    sent_fields: Final = json.dumps(
        dict((name, value) for name, value in caller_fields.items() if value not in (None, [], {}))
    )
    return ChatCompletionUserMessage(role="user", content=sent_fields)


def log_caller_request(kwargs: Mapping[str, object], caller_request: object) -> None:
    """Record every request field the caller sent as the logged `messages`, before any validation."""
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.update_messages(
            [_logged_request_message(caller_request, _sent_provider_fields(kwargs, _provider_request_fields()))]
        )


def _config_for_shape(provider_config: BaseDecisionsConfig, fields: RequestFields) -> BaseDecisionsConfig:
    match fields:
        case SystemOneRequestFields():
            return provider_config.systemone_config()
        case OpenAIDecisionRequestFields():
            return provider_config
        case _:
            assert_never(fields)


@dataclass(frozen=True, slots=True, repr=False)
class _Route:
    requested_model: str
    model: str
    custom_llm_provider: str
    provider_config: BaseDecisionsConfig
    api_base: str | None
    api_key: str | None = field(repr=False)


def _route(
    *,
    fields: RequestFields,
    model: str,
    custom_llm_provider: str | None,
    api_base: str | None,
    api_key: str | None,
    kwargs: Mapping[str, object],
) -> _Route:
    base_url_alias: Final = kwargs.get("base_url")
    call_api_base: Final = (
        base_url_alias if api_base is None and isinstance(base_url_alias, str) and base_url_alias else api_base
    )
    upstream_model, provider, dynamic_api_key, dynamic_api_base = litellm.get_llm_provider(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=call_api_base,
        api_key=api_key,
        litellm_params=GenericLiteLLMParams(use_litellm_proxy=kwargs.get("use_litellm_proxy") is True),
    )
    provider_config: Final = _config_for_shape(get_decisions_provider_config(upstream_model, provider), fields)
    if not upstream_model:
        raise litellm.BadRequestError(
            message="A model name is required for the Decisions API",
            model=model,
            llm_provider=provider,
        )
    try:
        canonical_model: Final = provider_config.canonical_model(upstream_model)
    except ValueError as error:
        raise litellm.BadRequestError(message=str(error), model=model, llm_provider=provider) from error
    return _Route(
        requested_model=model,
        model=canonical_model,
        custom_llm_provider=provider,
        provider_config=provider_config,
        api_base=dynamic_api_base or call_api_base,
        api_key=dynamic_api_key or api_key,
    )


def _invalid_request(error: ValueError | TypeError, route: _Route) -> litellm.BadRequestError:
    return litellm.BadRequestError(
        message=f"Invalid Decisions request: {error}",
        model=route.requested_model,
        llm_provider=route.custom_llm_provider,
    )


def _connection(route: _Route, kwargs: Mapping[str, object]) -> tuple[str, str | None]:
    try:
        connection_api_base, static_api_key = route.provider_config.resolve_connection(route.api_base, route.api_key)
        resolved_api_base: Final = route.provider_config.resolve_call_api_base(connection_api_base, route.model, kwargs)
    except (ValueError, httpx.InvalidURL) as error:
        raise litellm.BadRequestError(
            message=str(error), model=route.requested_model, llm_provider=route.custom_llm_provider
        ) from error
    if resolved_api_base is None:
        raise litellm.BadRequestError(
            message=route.provider_config.missing_api_base_message(route.custom_llm_provider),
            model=route.requested_model,
            llm_provider=route.custom_llm_provider,
        )
    resolved_api_key: Final = route.provider_config.resolve_credential(static_api_key, resolved_api_base, kwargs)
    if resolved_api_key is None and route.provider_config.api_key_required:
        raise litellm.AuthenticationError(
            message=route.provider_config.missing_api_key_message(route.custom_llm_provider),
            model=route.requested_model,
            llm_provider=route.custom_llm_provider,
        )
    return resolved_api_base, resolved_api_key


def _malformed_images_error(malformed: _MalformedImages, route: _Route) -> litellm.BadRequestError:
    return litellm.BadRequestError(
        message=(
            f"Invalid Decisions request: {malformed.count} input_image part(s) have an image_url that is "
            "neither a data:image/...;base64, URL nor an http(s) URL"
        ),
        model=route.requested_model,
        llm_provider=route.custom_llm_provider,
    )


def _unsupported_params_error(names: Sequence[str], route: _Route) -> litellm.UnsupportedParamsError:
    return litellm.UnsupportedParamsError(
        message=(
            f"{route.custom_llm_provider} does not support parameters: {list(names)}, "
            f"for model={route.requested_model}. "
            "To drop these, set `litellm.drop_params=True` or for proxy:\n\n"
            "`litellm_settings:\n drop_params: true`\n"
        ),
        model=route.requested_model,
        llm_provider=route.custom_llm_provider,
    )


def _nothing_left_error(nothing_left: NothingLeftAfterDrop, route: _Route) -> litellm.BadRequestError:
    return litellm.BadRequestError(
        message=(
            f"{route.custom_llm_provider} does not support parameters: {list(nothing_left.names)}, "
            f"for model={route.requested_model}, and dropping them leaves no {nothing_left.missing}"
        ),
        model=route.requested_model,
        llm_provider=route.custom_llm_provider,
    )


def _call_logging_obj(route: _Route, api_base: str, kwargs: Mapping[str, object]) -> LiteLLMLoggingObj | None:
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if not isinstance(logging_obj, LiteLLMLoggingObj):
        return None
    served_location: Final = route.provider_config.served_location(route.model, kwargs)
    logging_obj.update_from_kwargs(
        kwargs=dict(kwargs),
        model=route.model,
        litellm_params={
            "litellm_call_id": kwargs.get("litellm_call_id"),
            "api_base": route.provider_config.get_complete_url(api_base, route.model),
            "input_cost_per_query": (
                kwargs.get("input_cost_per_query")
                if route.custom_llm_provider in QUERY_PRICED_DECISIONS_PROVIDERS
                else None
            ),
            **({"vertex_location": served_location} if served_location is not None else {}),
        },
        custom_llm_provider=route.custom_llm_provider,
    )
    return logging_obj


def _translated_fields(
    fields: RequestFields, drops_params: bool
) -> RequestFields | UnsupportedParams | NothingLeftAfterDrop:
    if isinstance(fields, SystemOneRequestFields):
        return fields
    translated: Final = translated_questions(fields.questions, drops_params)
    if isinstance(translated, (UnsupportedParams, NothingLeftAfterDrop)):
        return translated
    return replace(fields, questions=translated.questions)


def _ir_call(
    route: _Route,
    fields: RequestFields,
    safety_identifier: str | None,
    timeout: float | httpx.Timeout | None,
    extra_headers: Mapping[str, str] | None,
    kwargs: Mapping[str, object],
) -> DecisionsCall:
    provider_config: Final = route.provider_config
    try:
        checked_fields: Final = _translated_fields(fields, _drops_params(kwargs))
    except (TypeError, ValueError) as error:
        raise _invalid_request(error, route) from error
    if isinstance(checked_fields, UnsupportedParams):
        raise _unsupported_params_error(checked_fields.names, route)
    if isinstance(checked_fields, NothingLeftAfterDrop):
        raise _nothing_left_error(checked_fields, route)
    try:
        headers: Final = decisions_outbound_headers(extra_headers, route.custom_llm_provider, kwargs)
        support: Final = _resolved_support(
            provider_config, route.model, route.custom_llm_provider, headers, kwargs, checked_fields
        )
        validated_fields, provider_documents = _split_provider_documents(
            checked_fields, provider_config, takes_pdf=support.pdf
        )
        request_safety_identifier: Final = _request_safety_identifier(safety_identifier, provider_config, kwargs)
        sent_fields: Final = _fields_without_unsupported_breakpoints(
            _fields_without_unsupported_media(validated_fields, support, kwargs), provider_config
        )
        request: Final = sent_fields.validate(
            safety_identifier=request_safety_identifier, drops_params=_drops_params(kwargs)
        )
    except ValidationError as error:
        raise _invalid_request(error, route) from error
    resolved_api_base, resolved_api_key = _connection(route, kwargs)
    caller_ir_request: Final = _without_malformed_images(
        _without_unsupported_breakpoints(
            _ir_request(
                request,
                request_safety_identifier,
                _caller_drops_params(kwargs),
                _dropped_request_image_positions(sent_fields, _drops_params(kwargs)),
                MappingProxyType(
                    {**_sent_provider_fields(kwargs, provider_config.provider_request_fields), **provider_documents}
                ),
            ),
            provider_config,
        ),
        _drops_params(kwargs),
    )
    if isinstance(caller_ir_request, _MalformedImages):
        raise _malformed_images_error(caller_ir_request, route)
    ir_request: Final = _provider_ir_request(
        caller_ir_request, provider_config=provider_config, headers=headers, support=support, kwargs=kwargs
    )
    if isinstance(ir_request, UnsupportedParams):
        raise _unsupported_params_error(ir_request.names, route)
    if isinstance(ir_request, NothingLeftAfterDrop):
        raise _nothing_left_error(ir_request, route)
    carried: Final = google_carry(kwargs.get(GOOGLE_REQUEST_KEY))
    google_request: Final = _google_request(
        sent_fields, provider_config, ir_request is caller_ir_request, carried, kwargs
    )
    if isinstance(google_request, _UnsentGoogleFields):
        raise litellm.UnsupportedParamsError(
            message=(
                f"{_unsent_reason(google_request, route.custom_llm_provider, route.requested_model)} "
                "Remove them, or set `drop_params` or `best_effort` in the request, or for proxy:\n\n"
                "`litellm_settings:\n drop_params: true`\n"
            ),
            model=route.requested_model,
            llm_provider=route.custom_llm_provider,
        )
    return DecisionsCall(
        model=route.model,
        requested_model=route.requested_model,
        custom_llm_provider=route.custom_llm_provider,
        provider_config=provider_config,
        request=request,
        ir_request=replace(ir_request, google_request=google_request, google_route=carried is not None),
        api_base=resolved_api_base,
        api_key=resolved_api_key,
        logging_obj=_call_logging_obj(route, resolved_api_base, kwargs),
        headers=headers,
        timeout=timeout,
        litellm_params=kwargs,
        caller_questions=caller_ir_request.questions,
    )


def _well_formed_native_input(
    request_input: object, checked: DecisionsIRState | DecisionsIRMessages, drops_params: bool
) -> object:
    malformed: Final = _malformed_image_count((*input_images(checked), *tool_output_images(checked)))
    if not malformed:
        return request_input
    if not drops_params:
        return _MalformedImages(count=malformed)
    return raw_messages_with_images_where(request_input, _is_well_formed_image) or _MalformedImages(count=malformed)


def _native_input(decision_input: object, drops_params: bool, takes_pdf: bool) -> object:
    request_input: Final = _request_input(decision_input, keeps_breakpoints=True, drops_params=drops_params)
    checked: Final = openai_input_to_ir(_OPENAI_INPUT_ADAPTER.validate_python(request_input))
    if takes_pdf or not has_file_input(checked):
        return _well_formed_native_input(request_input, checked, drops_params)
    if not drops_params:
        return UnsupportedParams(names=("input_file",))
    without_files: Final = without_raw_file_input(request_input)
    if not without_files:
        return NothingLeftAfterDrop(names=("input_file",), missing="input to decide on")
    return _well_formed_native_input(without_files, without_file_input(checked), drops_params)


def _named_fields(fields: OpenAIDecisionRequestFields, safety_identifier: object) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "questions": fields.questions,
            "audio": fields.audio,
            "videos": fields.videos,
            "documents": fields.documents,
            "assets": fields.assets,
            "prompt_cache_key": fields.prompt_cache_key,
            "prompt_cache_options": fields.prompt_cache_options,
            "safety_identifier": safety_identifier,
        }
    )


@dataclass(frozen=True, slots=True)
class _NativeBody:
    fields: Mapping[str, object]
    dropped_questions: tuple[DroppedQuestion, ...]


def _box_question(position: int, question: object) -> DroppedQuestion | None:
    entry: Final = as_str_mapping(question) or MappingProxyType({})
    if entry.get("type") != "box":
        return None
    return DroppedQuestion(position=position, name=_str_or_none(entry.get("name")))


def _str_within(value: object, max_length: int | None) -> str | None:
    text: Final = _str_or_none(value)
    return text if text is None or max_length is None or len(text) <= max_length else None


def _without_malformed_fields(
    body: Mapping[str, object], safety_identifier_max_length: int | None
) -> Mapping[str, object]:
    checked: Final = MappingProxyType(
        {
            "prompt_cache_key": _valid_prompt_cache_key(body.get("prompt_cache_key")),
            "prompt_cache_options": _valid_prompt_cache_options(body.get("prompt_cache_options")),
            "safety_identifier": _str_within(body.get("safety_identifier"), safety_identifier_max_length),
        }
    )
    return MappingProxyType(
        {
            name: checked.get(name, value)
            for name, value in body.items()
            if name not in checked or checked[name] is not None
        }
    )


def _is_sent(name: str, value: object) -> bool:
    return value is not None if name in _FIELDS_REFUSED_EVEN_EMPTY else bool(value)


def _supported_body(
    body: Mapping[str, object],
    support: _ResolvedSupport,
    drops_params: bool,
    safety_identifier_max_length: int | None,
) -> _NativeBody | UnsupportedParams | NothingLeftAfterDrop:
    questions: Final = as_object_list(body.get("questions")) or ()
    boxes: Final = () if support.box_questions else tuple(map(_box_question, range(len(questions)), questions))
    dropped: Final = tuple(box for box in boxes if box is not None)
    untaken: Final = (
        *(() if support.audio else ("audio",)),
        *(() if support.videos else ("videos",)),
        *(() if support.pdf else ("documents",)),
        *FIELDS_OPENAI_DECISIONS_CANNOT_TAKE,
    )
    unsupported: Final = (
        *(("box questions",) if dropped else ()),
        *(name for name in untaken if _is_sent(name, body.get(name))),
    )
    if unsupported and not drops_params:
        return UnsupportedParams(names=unsupported)
    if dropped and len(dropped) == len(questions):
        return NothingLeftAfterDrop(names=unsupported, missing="questions to answer")
    dropped_positions: Final = frozenset(question.position for question in dropped)
    kept_questions: Final = tuple(
        question for position, question in enumerate(questions) if position not in dropped_positions
    )
    supported: Final = MappingProxyType(
        {
            **{name: value for name, value in body.items() if name not in untaken},
            **({"questions": kept_questions} if dropped else {}),
        }
    )
    return _NativeBody(
        fields=_without_malformed_fields(supported, safety_identifier_max_length) if drops_params else supported,
        dropped_questions=dropped,
    )


def _native_openai_call(
    route: _Route,
    provider_config: OpenAIDecisionsConfig,
    fields: OpenAIDecisionRequestFields,
    safety_identifier: object,
    timeout: float | httpx.Timeout | None,
    extra_headers: Mapping[str, str] | None,
    kwargs: Mapping[str, object],
) -> NativeOpenAIDecisionsCall:
    drops_params: Final = _drops_params(kwargs)
    try:
        headers: Final = decisions_outbound_headers(extra_headers, route.custom_llm_provider, kwargs)
        support: Final = _resolved_support(
            provider_config, route.model, route.custom_llm_provider, headers, kwargs, fields
        )
        native_input: Final = _native_input(fields.input, drops_params, support.pdf)
    except ValidationError as error:
        raise _invalid_request(error, route) from error
    if isinstance(native_input, _MalformedImages):
        raise _malformed_images_error(native_input, route)
    if isinstance(native_input, UnsupportedParams):
        raise _unsupported_params_error(native_input.names, route)
    if isinstance(native_input, NothingLeftAfterDrop):
        raise _nothing_left_error(native_input, route)
    resolved_api_base, resolved_api_key = _connection(route, kwargs)
    try:
        sent_input: Final = json_value(native_input)
        body: Final = caller_body(kwargs, _named_fields(fields, safety_identifier))
    except (TypeError, ValueError) as error:
        raise _invalid_request(error, route) from error
    supported: Final = _supported_body(body, support, drops_params, provider_config.safety_identifier_max_length)
    if isinstance(supported, UnsupportedParams):
        raise _unsupported_params_error(supported.names, route)
    if isinstance(supported, NothingLeftAfterDrop):
        raise _nothing_left_error(supported, route)
    return NativeOpenAIDecisionsCall(
        model=route.model,
        requested_model=route.requested_model,
        custom_llm_provider=route.custom_llm_provider,
        provider_config=provider_config,
        body=MappingProxyType(
            {**supported.fields, "model": provider_config.request_model(route.model), "input": sent_input}
        ),
        dropped_questions=supported.dropped_questions,
        api_base=resolved_api_base,
        api_key=resolved_api_key,
        logging_obj=_call_logging_obj(route, resolved_api_base, kwargs),
        headers=headers,
        timeout=timeout,
        litellm_params=kwargs,
    )


def prepare_call(
    *,
    model: str,
    fields: RequestFields,
    safety_identifier: str | None,
    api_key: str | None,
    api_base: str | None,
    timeout: float | httpx.Timeout | None,
    custom_llm_provider: str | None,
    extra_headers: Mapping[str, str] | None,
    kwargs: Mapping[str, object],
) -> DecisionsCall | NativeOpenAIDecisionsCall:
    route: Final = _route(
        fields=fields,
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        api_key=api_key,
        kwargs=kwargs,
    )
    if (
        isinstance(fields, OpenAIDecisionRequestFields)
        and route.custom_llm_provider in _NATIVE_PROVIDERS
        and isinstance(route.provider_config, OpenAIDecisionsConfig)
    ):
        return _native_openai_call(
            route, route.provider_config, fields, safety_identifier, timeout, extra_headers, kwargs
        )
    return _ir_call(route, fields, safety_identifier, timeout, extra_headers, kwargs)


def _remote_image_urls(call: DecisionsCall) -> tuple[str, ...]:
    if not call.provider_config.inlines_remote_images or call.ir_request.google_request is not None:
        return ()
    return remote_image_urls(call.ir_request.input)


def _with_data_urls(call: DecisionsCall, data_urls: Mapping[str, str]) -> DecisionsCall:
    return replace(
        call, ir_request=replace(call.ir_request, input=with_inlined_images(call.ir_request.input, data_urls))
    )


def _remaining_image_bytes(call: DecisionsCall) -> int | None:
    total: Final = call.provider_config.max_total_image_bytes
    if not isinstance(call.provider_config, GeminiDecisionsConfig) or total is None:
        return None
    _checked_image_sizes(call)
    return total - sum(_decoded_image_bytes(image) for image in input_images(call.ir_request.input))


def _bounded_remote_images(
    urls: tuple[str, ...], remaining: int, timeout: float | httpx.Timeout | None
) -> tuple[str, ...]:
    state: tuple[int, tuple[str, ...]] = (remaining, ())  # rebind-ok: sequential budget without recursion
    for url in urls:
        available, images = state
        image = convert_url_to_base64(url, timeout=timeout, max_bytes=available)
        state = (available - _decoded_image_bytes(image), (*images, image))
    return state[1]


async def _async_bounded_remote_images(
    urls: tuple[str, ...], remaining: int, timeout: float | httpx.Timeout | None
) -> tuple[str, ...]:
    state: tuple[int, tuple[str, ...]] = (remaining, ())  # rebind-ok: sequential budget without recursion
    for url in urls:
        available, images = state
        image = await async_convert_url_to_base64(url, timeout=timeout, max_bytes=available)
        state = (available - _decoded_image_bytes(image), (*images, image))
    return state[1]


def _with_remote_images_inlined(call: DecisionsCall) -> DecisionsCall:
    remote_urls: Final = _remote_image_urls(call)
    if not remote_urls:
        return call
    remaining: Final = _remaining_image_bytes(call)
    if remaining is not None:
        images: Final = _bounded_remote_images(remote_urls, remaining, call.timeout)
        return _with_data_urls(call, MappingProxyType(dict(zip(remote_urls, images, strict=True))))
    return _with_data_urls(
        call, MappingProxyType({url: convert_url_to_base64(url, timeout=call.timeout) for url in remote_urls})
    )


async def _async_with_remote_images_inlined(call: DecisionsCall) -> DecisionsCall:
    remote_urls: Final = _remote_image_urls(call)
    if not remote_urls:
        return call
    remaining: Final = _remaining_image_bytes(call)
    data_urls: Final = (
        await async_convert_urls_to_base64(remote_urls, timeout=call.timeout)
        if remaining is None
        else await _async_bounded_remote_images(remote_urls, remaining, call.timeout)
    )
    return _with_data_urls(call, MappingProxyType(dict(zip(remote_urls, data_urls, strict=True))))


def _has_media_type_in(media_types: frozenset[str], image: DecisionsImage) -> bool:
    media_type: Final = image_media_type(image)
    return media_type is None or media_type in media_types


def _is_surely_kept_image(media_types: frozenset[str] | None, image: DecisionsImage) -> bool:
    if not _is_well_formed_image(image):
        return False
    if media_types is None:
        return True
    media_type: Final = image_media_type(image)
    return media_type is not None and media_type in media_types


def _with_images_surely_kept(
    decision_input: DecisionsIRState | DecisionsIRMessages, provider_config: BaseDecisionsConfig
) -> DecisionsIRState | DecisionsIRMessages:
    return with_images_where(decision_input, partial(_is_surely_kept_image, provider_config.image_media_types))


def _checked_image_types(call: DecisionsCall) -> DecisionsCall:
    media_types: Final = call.provider_config.image_media_types
    if media_types is None:
        return call
    found: Final = (image_media_type(image) for image in input_images(call.ir_request.input))
    unsupported: Final = tuple(
        dict.fromkeys(type_ for type_ in found if type_ is not None and type_ not in media_types)
    )
    if not unsupported:
        return call
    supported: Final = with_request_images_where(call.ir_request, partial(_has_media_type_in, media_types))
    if _drops_params(call.litellm_params) and not _leaves_no_input(supported.input):
        return replace(call, ir_request=supported)
    raise litellm.BadRequestError(
        message=(
            f"{call.custom_llm_provider} takes only {', '.join(sorted(media_types))} images, "
            f"got {', '.join(unsupported)}"
        ),
        model=call.requested_model,
        llm_provider=call.custom_llm_provider,
    )


def _checked_image_encoding(call: DecisionsCall) -> DecisionsCall:
    if not call.provider_config.sends_images_as_assets:
        return call
    unfit: Final = sum(1 for image in input_images(call.ir_request.input) if not fits_an_asset(image))
    if not unfit:
        return call
    fitting: Final = with_request_images_where(call.ir_request, fits_an_asset)
    if _drops_params(call.litellm_params) and not _leaves_no_input(fitting.input):
        return replace(call, ir_request=fitting)
    raise litellm.BadRequestError(
        message=(
            f"{call.custom_llm_provider} takes image base64 only in the base64 alphabet, and {unfit} image(s) "
            "have other characters, such as a line break"
        ),
        model=call.requested_model,
        llm_provider=call.custom_llm_provider,
    )


def _checked_image_count(call: DecisionsCall) -> DecisionsCall:
    max_images: Final = call.provider_config.max_images
    image_count: Final = len(input_images(call.ir_request.input)) + len(call.ir_request.assets)
    if max_images is None or image_count <= max_images:
        return call
    raise litellm.BadRequestError(
        message=f"{call.custom_llm_provider} takes at most {max_images} images per request, got {image_count}",
        model=call.requested_model,
        llm_provider=call.custom_llm_provider,
    )


def _checked_images(call: DecisionsCall) -> DecisionsCall:
    if call.ir_request.google_request is not None:
        return call
    return _checked_image_count(_checked_image_encoding(_checked_image_types(call)))


def _checked_inlined_images(call: DecisionsCall) -> DecisionsCall:
    if call.ir_request.google_request is not None:
        return call
    return _checked_image_sizes(_checked_image_types(call))


def _decoded_base64_bytes(data: str) -> int:
    return len(data.rstrip("=")) * 3 // 4


def _decoded_image_bytes(image: DecisionsImage) -> int:
    if isinstance(image, DecisionsBase64Image):
        return _decoded_base64_bytes(image.base64)
    marker_at: Final = image.lower().find(_BASE64_MARKER)
    return 0 if marker_at < 0 else _decoded_base64_bytes(image[marker_at + len(_BASE64_MARKER) :])


def _image_sizes(request: DecisionsIRRequest) -> tuple[int, ...]:
    return (
        *(_decoded_image_bytes(image) for image in input_images(request.input)),
        *(_decoded_base64_bytes(asset.data_base64) for asset in request.assets.values()),
    )


def _byte_limit(limit: int) -> str:
    return f"{limit:,} bytes ({limit / (1024 * 1024):g} MiB)"


def _image_size_error(call: DecisionsCall) -> str | None:
    sizes: Final = _image_sizes(call.ir_request)
    largest: Final = max(sizes, default=0)
    per_image: Final = call.provider_config.max_image_bytes
    total: Final = call.provider_config.max_total_image_bytes
    if per_image is not None and largest > per_image:
        return f"takes images of at most {_byte_limit(per_image)} each, got one of {largest:,} bytes"
    if total is not None and sum(sizes) > total:
        return f"takes at most {_byte_limit(total)} of images per request, got {sum(sizes):,} bytes"
    return None


def _checked_image_sizes(call: DecisionsCall) -> DecisionsCall:
    error: Final = _image_size_error(call)
    if error is None:
        return call
    raise litellm.BadRequestError(
        message=f"{call.custom_llm_provider} {error}",
        model=call.requested_model,
        llm_provider=call.custom_llm_provider,
    )


def _request_body(call: DecisionsCall) -> Mapping[str, object]:
    body: Final = call.provider_config.transform_decisions_request(
        model=call.model, request=call.ir_request, custom_llm_provider=call.custom_llm_provider
    )
    if isinstance(body, UnsupportedDecisionsRequest):
        raise litellm.BadRequestError(
            message=f"Decisions provider '{call.custom_llm_provider}' cannot serve this request: {body.reason}",
            model=call.requested_model,
            llm_provider=call.custom_llm_provider,
        )
    return body


def _logged_request_body(call: DecisionsCall) -> Mapping[str, object]:
    if isinstance(call.provider_config, GeminiDecisionsConfig):
        return ir_to_systemone_request(call.model, call.ir_request)
    return _request_body(call)


def _pricing_model(returned_model: str | None, call: DecisionsCall | NativeOpenAIDecisionsCall) -> str:
    returned: Final = get_model_cost_key(f"{call.custom_llm_provider}/{returned_model}")
    if returned is not None and cost_map_key_prices_anything(returned):
        return returned
    return f"{call.custom_llm_provider}/{call.model}"


def _format_response(response: DecisionsIRResponse, call: DecisionsCall) -> DecisionsResponse | OpenAIDecisionResponse:
    formatted: Final = _formatted_response(response, call)
    provider_cost: Final = call.provider_config.provider_reported_cost(response)
    formatted.set_hidden_params(
        {
            "model": f"{call.custom_llm_provider}/{call.model}",
            "custom_llm_provider": call.custom_llm_provider,
            "provider_response_model": _pricing_model(response.model, call),
            **({"additional_headers": {RESPONSE_COST_HEADER: provider_cost}} if provider_cost is not None else {}),
        }
    )
    return formatted


def _caller_answers(call: DecisionsCall, answers: Sequence[DecisionsIRAnswer]) -> tuple[DecisionsIRAnswer, ...]:
    sent_answers: Final = iter(answers)
    sent_question_ids: Final = frozenset(map(id, call.ir_request.questions))
    return tuple(
        next(sent_answers) if id(question) in sent_question_ids else DecisionsIRRefusal()
        for question in call.caller_questions
    )


def _formatted_response(
    response: DecisionsIRResponse, call: DecisionsCall
) -> DecisionsResponse | OpenAIDecisionResponse:
    caller_request: Final = replace(call.ir_request, questions=call.caller_questions)
    caller_response: Final = replace(response, answers=_caller_answers(call, response.answers))
    match call.request:
        case DecisionsRequestBody():
            return ir_to_systemone_response(caller_response, caller_request)
        case OpenAIDecisionRequestBody():
            return ir_to_openai_response(
                caller_response, caller_request, call.requested_model, call.provider_config.openai_evidence_fields
            )
        case _:
            assert_never(call.request)


def _map_upstream_exception(error: Exception, call: DecisionsCall | NativeOpenAIDecisionsCall) -> Exception:
    provider_label: Final = f"{call.custom_llm_provider[0].upper()}{call.custom_llm_provider[1:]}Exception"
    model: Final = f"{call.custom_llm_provider}/{call.model}"
    match error:
        case DecisionsResponseValidationError():
            return litellm.InternalServerError(
                message=f"{provider_label} - {error.message}", llm_provider=call.custom_llm_provider, model=model
            )
        case BaseLLMException(status_code_is_synthesized=True):
            return litellm.APIConnectionError(
                message=f"{provider_label} - {error.message}", llm_provider=call.custom_llm_provider, model=model
            )
        case _:
            return litellm.exception_type(
                model=model, custom_llm_provider=call.custom_llm_provider, original_exception=error
            )


async def _asend_ir(call: DecisionsCall) -> DecisionsResponse | OpenAIDecisionResponse:
    supported: Final = _checked_images(call)
    inlined: Final = _checked_inlined_images(await _async_with_remote_images_inlined(supported))
    body: Final = _request_body(inlined)
    try:
        response: Final = await _HANDLER.adecisions(
            model=inlined.model,
            custom_llm_provider=inlined.custom_llm_provider,
            logging_obj=inlined.logging_obj,
            provider_config=inlined.provider_config,
            request=inlined.ir_request,
            body=body,
            logged_body=body if inlined is supported else _logged_request_body(supported),
            api_base=inlined.api_base,
            api_key=inlined.api_key,
            headers=inlined.headers,
            timeout=inlined.timeout,
            litellm_params=inlined.litellm_params,
        )
    except Exception as error:
        raise _map_upstream_exception(error, inlined) from error
    return _format_response(response, inlined)


def _send_ir(call: DecisionsCall) -> DecisionsResponse | OpenAIDecisionResponse:
    supported: Final = _checked_images(call)
    inlined: Final = _checked_inlined_images(_with_remote_images_inlined(supported))
    body: Final = _request_body(inlined)
    try:
        response: Final = _HANDLER.decisions(
            model=inlined.model,
            custom_llm_provider=inlined.custom_llm_provider,
            logging_obj=inlined.logging_obj,
            provider_config=inlined.provider_config,
            request=inlined.ir_request,
            body=body,
            logged_body=body if inlined is supported else _logged_request_body(supported),
            api_base=inlined.api_base,
            api_key=inlined.api_key,
            headers=inlined.headers,
            timeout=inlined.timeout,
            litellm_params=inlined.litellm_params,
        )
    except Exception as error:
        raise _map_upstream_exception(error, inlined) from error
    return _format_response(response, inlined)


def _with_refusal(
    answers: tuple[OpenAIDecisionAnswer, ...], dropped: DroppedQuestion
) -> tuple[OpenAIDecisionAnswer, ...]:
    return (*answers[: dropped.position], OpenAIRefusalAnswer(name=dropped.name), *answers[dropped.position :])


def _format_native_response(
    response: OpenAIDecisionResponse, call: NativeOpenAIDecisionsCall
) -> OpenAIDecisionResponse:
    formatted: Final = response.model_copy(
        update={"answers": reduce(_with_refusal, call.dropped_questions, response.answers)}
    )
    formatted.set_hidden_params(
        {
            "model": f"{call.custom_llm_provider}/{call.model}",
            "custom_llm_provider": call.custom_llm_provider,
            "provider_response_model": _pricing_model(response.model, call),
            NATIVE_DECISIONS_RESPONSE: True,
        }
    )
    return formatted


_FIELDS_DROP_PARAMS_KEEPS: Final = frozenset(("model", "input", "questions"))
_MAX_NATIVE_RESENDS: Final = 2
_SENT_BODY_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_DROP_PARAMS_HINT: Final = (
    "To drop it, set `drop_params: true` in the request, in the deployment's litellm_params, or under litellm_settings."
)


def _body_without(body: Mapping[str, object], name: str) -> Mapping[str, object] | None:
    if name in _FIELDS_DROP_PARAMS_KEEPS:
        return None
    if name in body:
        return MappingProxyType({field: value for field, value in body.items() if field != name})
    sent: Final = _SENT_BODY_ADAPTER.validate_python(json_value(body))
    trimmed: Final = delete_nested_values(sent, (name,))
    return MappingProxyType(dict(trimmed)) if trimmed != sent else None


def _next_native_attempt(
    call: NativeOpenAIDecisionsCall, error: BaseLLMException, resends: int
) -> NativeOpenAIDecisionsCall | BaseLLMException:
    name: Final = openai_unknown_parameter(error)
    body: Final = None if name is None else _body_without(call.body, name)
    if body is None:
        return error
    if not _drops_params(call.litellm_params):
        return with_openai_error_hint(error, _DROP_PARAMS_HINT)
    if resends >= _MAX_NATIVE_RESENDS:
        return error
    return replace(call, body=without_unmodeled_fields(body) if resends == 0 else body)


def _native_post_attempt(call: NativeOpenAIDecisionsCall) -> httpx.Response | BaseLLMException:
    try:
        return _HANDLER.post_decisions(
            model=call.model,
            custom_llm_provider=call.custom_llm_provider,
            logging_obj=call.logging_obj,
            provider_config=call.provider_config,
            body=call.body,
            logged_body=call.body,
            api_base=call.api_base,
            api_key=call.api_key,
            headers=call.headers,
            timeout=call.timeout,
            litellm_params=call.litellm_params,
        )
    except BaseLLMException as error:
        return error


async def _anative_post_attempt(call: NativeOpenAIDecisionsCall) -> httpx.Response | BaseLLMException:
    try:
        return await _HANDLER.apost_decisions(
            model=call.model,
            custom_llm_provider=call.custom_llm_provider,
            logging_obj=call.logging_obj,
            provider_config=call.provider_config,
            body=call.body,
            logged_body=call.body,
            api_base=call.api_base,
            api_key=call.api_key,
            headers=call.headers,
            timeout=call.timeout,
            litellm_params=call.litellm_params,
        )
    except BaseLLMException as error:
        return error


def _post_native(call: NativeOpenAIDecisionsCall, resends: int) -> httpx.Response:
    outcome: Final = _native_post_attempt(call)
    if isinstance(outcome, httpx.Response):
        return outcome
    retry: Final = _next_native_attempt(call, outcome, resends)
    if isinstance(retry, BaseLLMException):
        raise retry
    return _post_native(retry, resends + 1)


async def _apost_native(call: NativeOpenAIDecisionsCall, resends: int) -> httpx.Response:
    outcome: Final = await _anative_post_attempt(call)
    if isinstance(outcome, httpx.Response):
        return outcome
    retry: Final = _next_native_attempt(call, outcome, resends)
    if isinstance(retry, BaseLLMException):
        raise retry
    return await _apost_native(retry, resends + 1)


async def _asend_native(call: NativeOpenAIDecisionsCall) -> OpenAIDecisionResponse:
    try:
        raw_response: Final = await _apost_native(call, resends=0)
        response: Final = call.provider_config.parse_native_response(call.custom_llm_provider, raw_response)
    except Exception as error:
        raise _map_upstream_exception(error, call) from error
    return _format_native_response(response, call)


def _send_native(call: NativeOpenAIDecisionsCall) -> OpenAIDecisionResponse:
    try:
        raw_response: Final = _post_native(call, resends=0)
        response: Final = call.provider_config.parse_native_response(call.custom_llm_provider, raw_response)
    except Exception as error:
        raise _map_upstream_exception(error, call) from error
    return _format_native_response(response, call)


async def asend(call: DecisionsCall | NativeOpenAIDecisionsCall) -> DecisionsResponse | OpenAIDecisionResponse:
    match call:
        case NativeOpenAIDecisionsCall():
            return await _asend_native(call)
        case DecisionsCall():
            return await _asend_ir(call)
        case _:
            assert_never(call)


def send(call: DecisionsCall | NativeOpenAIDecisionsCall) -> DecisionsResponse | OpenAIDecisionResponse:
    match call:
        case NativeOpenAIDecisionsCall():
            return _send_native(call)
        case DecisionsCall():
            return _send_ir(call)
        case _:
            assert_never(call)


def reject_other_format(*, model: str, kwargs: Mapping[str, object], field_name: str, other_function: str) -> None:
    if field_name not in kwargs:
        return
    raise litellm.BadRequestError(
        message=f"Requests with '{field_name}' go through litellm.{other_function}",
        model=model,
        llm_provider="",
    )


def reject_images_next_to_input(*, model: str, kwargs: Mapping[str, object]) -> None:
    if not kwargs.get("images") or _drops_params(kwargs):
        return
    raise litellm.BadRequestError(
        message=(
            "images belongs to the System One format; with input (OpenAI format), "
            "send images as input_image content parts"
        ),
        model=model,
        llm_provider="",
    )
