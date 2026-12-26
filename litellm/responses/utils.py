import base64
import copy
import os
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    NoReturn,
    Optional,
    Protocol,
    TypeVar,
    Union,
    cast,
    get_type_hints,
    overload,
    runtime_checkable,
)

from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import TypedDict as ExtraItemsTypedDict
from typing_extensions import TypeIs  # noqa: TID251  # narrows untyped wire payloads without a runtime conversion

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    decoded_json_object,
    iter_items,
    json_contains,
    require_attributes,
)
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_value
from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils
from litellm.llms.base_llm.responses.transformation import (
    ANY_REASONING_FIELD_VALUES,
    REASONING_SUMMARY_VALUES,
    BaseResponsesAPIConfig,
    ReasoningFieldValues,
    ReasoningSummaryLevel,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.types.llms.openai import (
    AllMessageValues,
    InputTokensDetails,
    OutputTokensDetails,
    ResponseAPIUsage,
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamOptions,
    ResponseText,
)
from litellm.types.responses.main import DecodedResponseId
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CompletionTokensDetailsWrapper,
    ModelInfo,
    PromptTokensDetailsWrapper,
    ProviderSpecificHeader,
    SpecialEnums,
    Usage,
    text_tokens_without_nested_reasoning,
)

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_PROVIDER_SPECIFIC_HEADER_ADAPTER: Final[
    TypeAdapter[ProviderSpecificHeader | Sequence[ProviderSpecificHeader] | None]
] = TypeAdapter(ProviderSpecificHeader | Sequence[ProviderSpecificHeader] | None)
_REASONING_FIELDS_ONLY_ITS_ORIGIN_RESOLVES: Final = frozenset({"encrypted_content", "id", "status"})
_ENCRYPTED_OUTPUT_ITEM_TYPES: Final = frozenset({"reasoning", "compaction"})
_OUTPUT_ITEM_EVENT_TYPES: Final = frozenset({"response.output_item.added", "response.output_item.done"})
_REASONING_ITEM_EVENT_TYPES: Final = frozenset(
    {
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
    }
)
_CONTENT_PART_EVENT_TYPES: Final = frozenset({"response.content_part.added", "response.content_part.done"})


class _UsageExtraFields(ExtraItemsTypedDict, total=False, extra_items=object):
    pass


class _LooksUpById(Protocol):
    def get(self, key: str, /) -> object: ...


_NO_MODEL_INFO: Final[Mapping[str, object]] = MappingProxyType({})


class _ParamItems(Protocol):
    def items(self) -> Iterable[tuple[str, object]]: ...


def _special_params(value: object) -> Mapping[str, object]:
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        return mapping
    return dict(require_attributes(value, _ParamItems, "items").items())


def _names_nested_path(path: object) -> bool:
    return json_contains(path, ".") or json_contains(path, "[")


def _without_nested_path(params: dict[str, object], path: object) -> dict[str, object]:
    return delete_nested_value(params, path) if isinstance(path, str) else copy.deepcopy(params)


def _apply_nested_drop_params(params: dict[str, object], additional_drop_params: object) -> dict[str, object]:
    nested_paths: Final = tuple(path for path in iter_items(additional_drop_params or ()) if _names_nested_path(path))
    return reduce(_without_nested_path, nested_paths, params)


def _output_token_detail(details: object, field: str) -> int | None:
    value: Final = getattr(details, field, None)
    return value if isinstance(value, int) else None


_TOKEN_DETAILS_FIELDS_BY_REALTIME_ALIAS: Final = (
    ("input_tokens_details", "input_token_details"),
    ("output_tokens_details", "output_token_details"),
)
_TOKEN_COUNT: Final = TypeAdapter(int)


def _without_null_counts(details: object) -> object:
    fields: Final = as_str_mapping(details)
    return details if fields is None else {key: value for key, value in fields.items() if value is not None}


def _token_details(usage: Mapping[str, object]) -> Mapping[str, object]:
    return {
        field: _without_null_counts(usage.get(alias) if usage.get(field) is None and alias in usage else usage[field])
        for field, alias in _TOKEN_DETAILS_FIELDS_BY_REALTIME_ALIAS
        if field in usage or alias in usage
    }


def _token_count(value: object) -> int | None:
    try:
        return _TOKEN_COUNT.validate_python(value)
    except ValidationError:
        return None


def _valid_total(total: int | None, reported: tuple[int | None, int | None]) -> int | None:
    if total is None or any(count is not None and count > total for count in reported):
        return None
    return total


def _reported_or_derived(reported: int | None, total: int | None, other: int | None) -> int | None:
    if reported is not None:
        return reported
    if total is None or other is None:
        return None
    return total - other


def _reasoning_tokens(usage: Mapping[str, object]) -> int:
    details: Final = as_str_mapping(_token_details(usage).get("output_tokens_details"))
    return (None if details is None else _token_count(details.get("reasoning_tokens"))) or 0


@dataclass(frozen=True, slots=True)
class _KnownCounts:
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int


def _known_counts(usage: Mapping[str, object]) -> _KnownCounts:
    reported_input: Final = _token_count(usage.get("input_tokens"))
    reported_output: Final = _token_count(usage.get("output_tokens"))
    total: Final = _valid_total(_token_count(usage.get("total_tokens")), (reported_input, reported_output))
    return _KnownCounts(
        _reported_or_derived(reported_input, total, reported_output),
        _reported_or_derived(reported_output, total, reported_input),
        total,
        _reasoning_tokens(usage),
    )


def _counts(input_tokens: int, output_tokens: int, total: int | None) -> Mapping[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens if total is None else total,
    }


def _filled_counts(known: _KnownCounts, estimate: Callable[[], ResponseAPIUsage]) -> Mapping[str, int]:
    match known:
        case _KnownCounts(input_tokens=int() as input_tokens, output_tokens=int() as output_tokens):
            return _counts(input_tokens, output_tokens, known.total_tokens)
        case _KnownCounts(input_tokens=None, output_tokens=None, total_tokens=int() as total):
            input_share: Final = _input_share_of_total(estimate(), total)
            return _counts(input_share, total - input_share, total)
        case _KnownCounts(input_tokens=input_tokens, output_tokens=output_tokens, reasoning_tokens=reasoning_tokens):
            estimated: Final = estimate()
            return _counts(
                estimated.input_tokens if input_tokens is None else input_tokens,
                _estimated_output(estimated, reasoning_tokens) if output_tokens is None else output_tokens,
                known.total_tokens,
            )


def _input_share_of_total(estimated: ResponseAPIUsage, total: int) -> int:
    estimated_total: Final = estimated.input_tokens + estimated.output_tokens
    return 0 if estimated_total == 0 else round(total * estimated.input_tokens / estimated_total)


def _estimated_output(estimated: ResponseAPIUsage, reported_reasoning_tokens: int) -> int:
    details: Final = estimated.output_tokens_details
    estimated_reasoning_tokens: Final = (None if details is None else details.reasoning_tokens) or 0
    visible_tokens: Final = estimated.output_tokens - estimated_reasoning_tokens
    return visible_tokens + (reported_reasoning_tokens or estimated_reasoning_tokens)


def _usage_or_invalid_paths(fields: Mapping[str, object]) -> ResponseAPIUsage | tuple[tuple[int | str, ...], ...]:
    try:
        return ResponseAPIUsage.model_validate(fields)
    except ValidationError as invalid:
        return tuple(error["loc"] for error in invalid.errors())


def _without_path(fields: Mapping[str, object], path: Sequence[int | str]) -> Mapping[str, object]:
    match path:
        case (str() as key, str() as inner, *_) if (nested := as_str_mapping(fields.get(key))) is not None and (
            inner in nested
        ):
            return {**fields, key: _without_path(nested, path[1:])}
        case _:
            return {name: value for name, value in fields.items() if name not in path[:1]}


def _usage_keeping_valid_fields(fields: Mapping[str, object]) -> ResponseAPIUsage:
    match _usage_or_invalid_paths(fields):
        case ResponseAPIUsage() as usage:
            return usage
        case invalid_paths:
            return _usage_keeping_valid_fields(reduce(_without_path, invalid_paths, fields))


def responses_api_response_keeping_valid_fields(fields: Mapping[str, object]) -> ResponsesAPIResponse:
    try:
        return ResponsesAPIResponse.model_validate(fields)
    except ValidationError as error:
        invalid: Final = frozenset(str(detail["loc"][0]) for detail in error.errors())
    try:
        valid_part: Final = ResponsesAPIResponse.model_validate(
            {key: value for key, value in fields.items() if key not in invalid}
        )
    except ValidationError:
        return ResponsesAPIResponse.model_construct(None, **fields)
    return valid_part.model_copy(update={key: value for key, value in fields.items() if key in invalid})


def responses_api_response_typed_where_valid(response: ResponsesAPIResponse) -> ResponsesAPIResponse:
    return response.model_copy(update=dict(responses_api_response_keeping_valid_fields(dict(response))))


@runtime_checkable
class FillsMissingUsageCounts(Protocol):
    def usage_with_missing_counts_filled(self, usage: object) -> ResponseAPIUsage | None: ...


def _cache_write_lifetimes(cache_write_tokens_details: object) -> CacheCreationTokenDetails | None:
    """OpenAI Responses splits `cache_write_tokens` into `ttl_30m_tokens` and `ttl_12h_tokens`."""
    ttl_30m_tokens: Final = _output_token_detail(cache_write_tokens_details, "ttl_30m_tokens")
    ttl_12h_tokens: Final = _output_token_detail(cache_write_tokens_details, "ttl_12h_tokens")
    if ttl_30m_tokens is None and ttl_12h_tokens is None:
        return None
    return CacheCreationTokenDetails(
        ephemeral_30m_input_tokens=ttl_30m_tokens, ephemeral_12h_input_tokens=ttl_12h_tokens
    )


def _is_object_sequence(value: object) -> TypeIs[Sequence[object]]:  # guard-ok: a list is a Sequence of anything
    return isinstance(value, list)


def _is_object_dict(
    value: object,
) -> TypeIs[dict[str, object]]:  # guard-ok: wire dicts have str keys  # mutable-ok: callers rewrite ids in place
    return isinstance(value, dict)


def _prompt_tokens_details_wrapper(details: object) -> PromptTokensDetailsWrapper:
    if _is_object_dict(details):
        input_details: Final = InputTokensDetails.model_validate(details)
        input_fields: Final = decoded_json_object(input_details.model_dump(exclude={"cache_write_tokens_details"}))
        return PromptTokensDetailsWrapper(
            **input_fields,
            cache_creation_token_details=_cache_write_lifetimes(input_details.cache_write_tokens_details),
        )
    return PromptTokensDetailsWrapper(
        cached_tokens=getattr(details, "cached_tokens", None),
        audio_tokens=getattr(details, "audio_tokens", None),
        text_tokens=getattr(details, "text_tokens", None),
        image_tokens=getattr(details, "image_tokens", None),
        cached_tokens_details=getattr(details, "cached_tokens_details", None),
        video_tokens=getattr(details, "video_tokens", None),
        cache_write_tokens=getattr(details, "cache_write_tokens", None),
        cache_creation_token_details=_cache_write_lifetimes(getattr(details, "cache_write_tokens_details", None)),
        cache_type=getattr(details, "cache_type", None),
        web_search_requests=getattr(details, "web_search_requests", None),
        google_maps_grounding_requests=getattr(details, "google_maps_grounding_requests", None),
    )


def normalize_responses_api_stream_options(
    stream_options: object,
) -> ResponsesAPIStreamOptions | None:
    if not isinstance(stream_options, Mapping):
        return None
    include_obfuscation: Final = stream_options.get("include_obfuscation")
    if not isinstance(include_obfuscation, bool):
        return None
    return ResponsesAPIStreamOptions(include_obfuscation=include_obfuscation)


def _is_chat_text_part(part: object) -> bool:
    return isinstance(part, dict) and part.get("type") == "text"


def _as_input_text_part(part: object) -> object:
    if isinstance(part, dict) and part.get("type") == "text":
        return {**part, "type": "input_text"}
    return part


_RequestInputT = TypeVar("_RequestInputT")
_StreamEventT = TypeVar("_StreamEventT", bound=BaseModel)


def _provider_mapped_params(
    config: BaseResponsesAPIConfig,
    params: ResponsesAPIOptionalRequestParams,
    model: str,
    drop_params: bool,
    declared_reasoning_efforts: Collection[str] | None,
    allowed_openai_params: Collection[str],
) -> Mapping[str, object]:
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.llms.openai_like.dynamic_config import MapsAllowedResponsesParams

    if isinstance(config, MapsAllowedResponsesParams):
        return config.map_openai_params_for_deployment(
            params,
            model,
            drop_params,
            declared_reasoning_efforts=declared_reasoning_efforts,
            allowed_openai_params=allowed_openai_params,
        )
    if (
        declared_reasoning_efforts is not None
        and isinstance(config, OpenAIResponsesAPIConfig)
        and config.honors_declared_reasoning_efforts()
    ):
        return config.map_openai_params_for_deployment(
            params, model, drop_params, declared_reasoning_efforts=declared_reasoning_efforts
        )
    return config.map_openai_params(response_api_optional_params=params, model=model, drop_params=drop_params)


def _param_mapping_model(config: BaseResponsesAPIConfig, model: str, base_model: str | None) -> str:
    """The catalogued base model of a deployment whose name says nothing about its model, else the name itself.

    A GPT-5 name keeps its own rules, and so does an o-series base model, because Azure picks its o-series config
    from the deployment name. A regional row such as azure/eu/gpt-5.2 reads as its global row, which is the one that
    carries the reasoning flags.
    """
    from litellm.utils import has_catalog_entry

    if not base_model or not config.deployment_names_wrap_openai_models():
        return model
    if litellm.AzureOpenAIGPT5Config.is_model_gpt_5_model(model):
        return model
    if litellm.openaiOSeriesConfig.is_model_o_series_model(model=base_model):
        return model
    provider: Final = config.custom_llm_provider.value
    if not has_catalog_entry(base_model, provider):
        return model
    global_row: Final = base_model.rsplit("/", 1)[-1]
    return global_row if has_catalog_entry(global_row, provider) else base_model


class ResponsesAPIRequestUtils:
    """Helper utils for constructing ResponseAPI requests"""

    @staticmethod
    def shape_prompt_managed_message_for_responses(message: object) -> object:
        if not isinstance(message, dict) or message.get("role") == "assistant":
            return message
        content: object = message.get("content")
        if not isinstance(content, list) or not any(_is_chat_text_part(part) for part in content):
            return message
        shaped_content: Final = [_as_input_text_part(part) for part in content]
        return {**message, "content": shaped_content}

    @staticmethod
    def responses_input_to_chat_messages(
        input: str | ResponseInputParam | None,
    ) -> list[AllMessageValues]:
        if input is None:
            return []
        if isinstance(input, str):
            return [{"role": "user", "content": input}]
        return [item for item in input if isinstance(item, dict) and "role" in item]

    @staticmethod
    def merge_prompt_management_input(
        original_input: str | ResponseInputParam,
        client_input: list[AllMessageValues],
        merged_input: list[AllMessageValues],
    ) -> list[object]:
        shape: Final = ResponsesAPIRequestUtils.shape_prompt_managed_message_for_responses
        if isinstance(original_input, str):
            return [shape(message) for message in merged_input]

        original_items: Final = tuple(original_input)
        client_item_ids: Final = frozenset(id(item) for item in client_input)
        message_positions = tuple(index for index, item in enumerate(original_items) if id(item) in client_item_ids)

        if len(message_positions) == len(original_items):
            return [shape(message) for message in merged_input]
        if not message_positions:
            verbose_logger.warning(
                "Prompt management hook returned messages without Responses API input messages; merged messages were ignored"
            )
            return [*original_items]

        corresponding_messages: Final = len(client_input) == len(merged_input) and all(
            original.get("role") == merged.get("role")
            and (not isinstance(original.get("id"), str) or original.get("id") == merged.get("id"))
            for original, merged in zip(client_input, merged_input)
        )
        if corresponding_messages:
            merged_by_position: Final = dict(zip(message_positions, merged_input))
            return [
                shape(merged_by_position[index]) if index in merged_by_position else item
                for index, item in enumerate(original_items)
            ]

        all_messages_preserved = all(any(original is merged for merged in merged_input) for original in client_input)
        if all_messages_preserved:
            prefixes: Final = {
                id(original_items[position]): original_items[
                    message_positions[index - 1] + 1 if index else 0 : position
                ]
                for index, position in enumerate(message_positions)
            }
            trailing_items: Final = original_items[message_positions[-1] + 1 :]
            return [item for merged in merged_input for item in (*prefixes.get(id(merged), ()), shape(merged))] + list(
                trailing_items
            )

        verbose_logger.warning(
            "Prompt management hook replaced Responses API messages; non-message input items were dropped"
        )
        return [shape(message) for message in merged_input]

    @staticmethod
    def merge_client_forwarded_headers(
        extra_headers: dict[str, object] | None,
        client_headers: dict[str, str] | None,
    ) -> dict[str, object] | None:
        """
        Merge headers forwarded by the proxy (`headers` kwarg, set when
        `forward_client_headers_to_llm_api` is enabled) into `extra_headers`.

        `extra_headers` wins on conflicts, since it is set explicitly by the caller.
        Header names are compared case-insensitively, as HTTP defines them.
        """
        if not client_headers:
            return extra_headers
        if not extra_headers:
            return dict(client_headers)
        explicit_names: Final = frozenset(name.lower() for name in extra_headers)
        return {
            **{name: value for name, value in client_headers.items() if name.lower() not in explicit_names},
            **extra_headers,
        }

    @staticmethod
    def merge_provider_specific_headers(
        extra_headers: Mapping[str, object] | None,
        provider_specific_header: object,
        custom_llm_provider: str | None,
    ) -> dict[str, object] | None:  # mutable-ok: legacy Responses request fields require a dict
        scoped_headers: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
            provider_specific_header=_PROVIDER_SPECIFIC_HEADER_ADAPTER.validate_python(provider_specific_header),
            custom_llm_provider=custom_llm_provider,
        )
        if extra_headers is None and not scoped_headers:
            return None
        return {**(extra_headers or {}), **scoped_headers}

    @staticmethod
    def _check_valid_arg(
        supported_params: list[str] | None,
        non_default_params: Mapping[str, object],
        drop_params: bool | None,
        custom_llm_provider: str | None,
        model: str,
    ):
        if supported_params is None:
            return
        unsupported_params: Final = {}
        for k in non_default_params:
            if k not in supported_params:
                unsupported_params[k] = non_default_params[k]
        if unsupported_params:
            if litellm.drop_params is True or (drop_params is not None and drop_params is True):
                pass
            else:
                raise litellm.UnsupportedParamsError(
                    status_code=500,
                    message=f"{custom_llm_provider} does not support parameters: {unsupported_params}, for model={model}. To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n",
                )

    @staticmethod
    def get_optional_params_responses_api(
        model: str,
        responses_api_provider_config: BaseResponsesAPIConfig,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        allowed_openai_params: Sequence[str] | None = None,
        drop_params: bool | None = None,
        declared_reasoning_efforts: Collection[str] | None = None,
        base_model: str | None = None,
    ) -> dict[str, object]:
        """
        Get optional parameters for the responses API.

        Args:
            params: Dictionary of all parameters
            model: The model name
            responses_api_provider_config: The provider configuration for responses API

        Returns:
            A dictionary of supported parameters for the responses API
        """
        from litellm.utils import apply_openai_param_overrides

        # Remove None values and internal parameters
        # Get supported parameters for the model
        supported_params: Final = responses_api_provider_config.get_supported_openai_params(model)

        should_drop_params: Final = litellm.drop_params or drop_params is True

        non_default_params: Final = cast(dict, response_api_optional_params)
        # Check for unsupported parameters
        ResponsesAPIRequestUtils._check_valid_arg(
            supported_params=[*supported_params, *allowed_openai_param_names(allowed_openai_params)],
            non_default_params=non_default_params,
            drop_params=should_drop_params,
            custom_llm_provider=responses_api_provider_config.custom_llm_provider,
            model=model,
        )

        # Map parameters to provider-specific format
        mapped_params: Final[dict[str, object]] = TypeAdapter(dict[str, object]).validate_python(
            _provider_mapped_params(
                responses_api_provider_config,
                response_api_optional_params,
                _param_mapping_model(responses_api_provider_config, model, base_model),
                should_drop_params,
                declared_reasoning_efforts,
                allowed_openai_param_names(allowed_openai_params),
            ),
            strict=True,
        )

        stream_options: Final = normalize_responses_api_stream_options(mapped_params.get("stream_options"))
        params_with_normalized_stream_options: Final[dict[str, object]] = {
            **{key: value for key, value in mapped_params.items() if key != "stream_options"},
            **({} if stream_options is None else {"stream_options": stream_options}),
        }

        # add any allowed_openai_params to the mapped_params
        return apply_openai_param_overrides(
            optional_params=params_with_normalized_stream_options,
            non_default_params=non_default_params,
            allowed_openai_params=allowed_openai_params,
        )

    @staticmethod
    def get_requested_response_api_optional_param(
        params: dict[str, object],
    ) -> ResponsesAPIOptionalRequestParams:
        """
        Filter parameters to only include those defined in ResponsesAPIOptionalRequestParams.

        Args:
            params: Dictionary of parameters to filter

        Returns:
            ResponsesAPIOptionalRequestParams instance with only the valid parameters
        """
        from litellm.utils import PreProcessNonDefaultParams

        valid_keys: Final = get_type_hints(ResponsesAPIOptionalRequestParams).keys()
        custom_llm_provider: Final = params.pop("custom_llm_provider", None)
        special_params: Final = params.pop("kwargs", {})

        additional_drop_params: Final = params.pop("additional_drop_params", None)
        non_default_params: Final = _apply_nested_drop_params(
            PreProcessNonDefaultParams.base_pre_process_non_default_params(
                passed_params=params,
                special_params=_special_params(special_params),
                custom_llm_provider=custom_llm_provider,
                additional_drop_params=additional_drop_params,
                default_param_values={k: None for k in valid_keys},
                additional_endpoint_specific_params=["input"],
            ),
            additional_drop_params,
        )

        # decode previous_response_id if it's a litellm encoded id
        previous_response_id: Final = non_default_params.get("previous_response_id")
        if isinstance(previous_response_id, str):
            decoded_previous_response_id: Final = (
                ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(
                    previous_response_id
                )
            )
            non_default_params["previous_response_id"] = decoded_previous_response_id

        if "metadata" in non_default_params:
            from litellm.utils import add_openai_metadata

            raw_metadata: Final = non_default_params["metadata"]
            converted_metadata: Final = add_openai_metadata(raw_metadata if _is_object_dict(raw_metadata) else None)
            if converted_metadata is not None:
                non_default_params["metadata"] = converted_metadata
            else:
                non_default_params.pop("metadata", None)

        return cast(ResponsesAPIOptionalRequestParams, non_default_params)

    # fmt: off
    @overload
    @staticmethod
    def update_responses_api_response_id_with_model_id(
        responses_api_response: ResponsesAPIResponse,
        custom_llm_provider: str | None,
        litellm_metadata: Mapping[str, object] | None = None,
    ) -> ResponsesAPIResponse: 
        ...

    @overload
    @staticmethod
    def update_responses_api_response_id_with_model_id(
        responses_api_response: dict[str, object],
        custom_llm_provider: str | None,
        litellm_metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        ...

    # fmt: on

    @staticmethod
    def update_responses_api_response_id_with_model_id(
        responses_api_response: ResponsesAPIResponse | dict[str, Any],
        custom_llm_provider: str | None,
        litellm_metadata: Mapping[str, object] | None = None,
    ) -> ResponsesAPIResponse | dict[str, object]:
        """Update the responses_api_response_id with model_id and custom_llm_provider.

        Handles both ``ResponsesAPIResponse`` objects and plain dictionaries returned
        by some streaming providers.
        """
        litellm_metadata = litellm_metadata or {}
        model_info: Final = litellm_metadata.get("model_info") or _NO_MODEL_INFO
        model_id: Final = require_attributes(model_info, _LooksUpById, "get").get("id")

        # access the response id based on the object type
        if isinstance(responses_api_response, dict):
            response_id = responses_api_response.get("id")
        else:
            response_id = getattr(responses_api_response, "id", None)

        # If no response_id, return the response as-is (likely an error response)
        if response_id is None:
            return responses_api_response

        if ResponsesAPIRequestUtils._is_litellm_encoded_response_id(response_id):
            return responses_api_response

        updated_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
            model_id=model_id,
            custom_llm_provider=custom_llm_provider,
            response_id=response_id,
        )

        if isinstance(responses_api_response, dict):
            responses_api_response["id"] = updated_id
        else:
            responses_api_response.id = updated_id

        if litellm_metadata.get("encrypted_content_affinity_enabled"):
            responses_api_response = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(
                response=responses_api_response,
                model_id=model_id,
            )

        # Encode container IDs in the response output
        responses_api_response = ResponsesAPIRequestUtils._update_container_ids_in_response(
            responses_api_response=responses_api_response,
            custom_llm_provider=custom_llm_provider,
            litellm_metadata=litellm_metadata,
        )

        return responses_api_response

    _update_responses_api_response_id_with_model_id = update_responses_api_response_id_with_model_id

    @staticmethod
    def _build_encrypted_item_id(model_id: object, item_id: str) -> str:
        """Encode model_id into an output item ID for encrypted-content items.

        Format: ``encitem_{base64("litellm:model_id:{model_id};item_id:{original_id}")}``
        """
        assembled: Final = f"litellm:model_id:{model_id};item_id:{item_id}"
        encoded: Final = base64.b64encode(assembled.encode("utf-8")).decode("utf-8")
        return f"encitem_{encoded}"

    @staticmethod
    def decode_encrypted_item_id(encoded_id: str) -> dict[str, str] | None:
        """Decode a litellm-encoded encrypted-content item ID.

        Returns a dict with ``model_id`` and ``item_id`` keys, or ``None`` if
        the string is not a litellm-encoded item ID.
        """
        if not encoded_id.startswith("encitem_"):
            return None
        try:
            cleaned = encoded_id[len("encitem_") :]
            # Restore any padding that may have been stripped in transit
            missing: Final = len(cleaned) % 4
            if missing:
                cleaned += "=" * (4 - missing)
            decoded: Final = base64.b64decode(cleaned.encode("utf-8")).decode("utf-8")
            # Split on first ";" only so that semicolons inside item_id are preserved
            parts: Final = decoded.split(";", 1)
            if len(parts) < 2:
                return None
            model_id: Final = parts[0].replace("litellm:model_id:", "")
            item_id: Final = parts[1].replace("item_id:", "")
            return {"model_id": model_id, "item_id": item_id}
        except Exception:
            return None

    _decode_encrypted_item_id = decode_encrypted_item_id

    @staticmethod
    def affinity_model_id(litellm_metadata: Mapping[str, object] | None) -> str | None:
        if not litellm_metadata or not litellm_metadata.get("encrypted_content_affinity_enabled"):
            return None
        model_info: Final = litellm_metadata.get("model_info")
        model_id: Final = model_info.get("id") if _is_object_dict(model_info) else None
        return model_id if isinstance(model_id, str) and model_id else None

    @staticmethod
    def affinity_item_id(item_type: object, item_id: object, encrypted_content: object, model_id: object) -> str | None:
        """The ``encitem_`` id an output item carries under encrypted-content affinity, or ``None`` to keep its id.

        Reasoning and compaction items qualify by type, so a stream encodes them before their
        ``encrypted_content`` arrives and every event agrees with the final response.
        """
        if not isinstance(item_id, str) or not item_id:
            return None
        if ResponsesAPIRequestUtils.decode_encrypted_item_id(item_id) is not None:
            return None
        encrypted_type: Final = isinstance(item_type, str) and item_type in _ENCRYPTED_OUTPUT_ITEM_TYPES
        if not encrypted_type and not (isinstance(encrypted_content, str) and encrypted_content):
            return None
        return ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, item_id)

    @staticmethod
    def _reasoning_event_item_id(event_type: object, part_type: object, item_id: object, model_id: str) -> str | None:
        if not isinstance(event_type, str):
            return None
        scoped_to_reasoning: Final = event_type in _REASONING_ITEM_EVENT_TYPES or (
            event_type in _CONTENT_PART_EVENT_TYPES and part_type == "reasoning_text"
        )
        if not scoped_to_reasoning:
            return None
        return ResponsesAPIRequestUtils.affinity_item_id("reasoning", item_id, None, model_id)

    @staticmethod
    def _affinity_item_updates(
        item_type: object, item_id: object, encrypted_content: object, model_id: object
    ) -> Mapping[str, str]:
        encoded_id: Final = ResponsesAPIRequestUtils.affinity_item_id(item_type, item_id, encrypted_content, model_id)
        wrapped: Final = (
            ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(encrypted_content, model_id)
            if isinstance(encrypted_content, str) and encrypted_content
            else None
        )
        return MappingProxyType(
            {key: value for key, value in (("id", encoded_id), ("encrypted_content", wrapped)) if value is not None}
        )

    @staticmethod
    def encode_stream_event_for_affinity(event: _StreamEventT, model_id: str) -> _StreamEventT:
        """The stream event with the item id and wrapped ``encrypted_content`` the final response carries."""
        event_type: Final = attribute_or_none(event, "type")
        if isinstance(event_type, str) and event_type in _OUTPUT_ITEM_EVENT_TYPES:
            item: Final = attribute_or_none(event, "item")
            if not isinstance(item, BaseModel):
                return event
            item_updates: Final = ResponsesAPIRequestUtils._affinity_item_updates(
                attribute_or_none(item, "type"),
                attribute_or_none(item, "id"),
                attribute_or_none(item, "encrypted_content"),
                model_id,
            )
            return event.model_copy(update={"item": item.model_copy(update=item_updates)}) if item_updates else event
        part: Final = attribute_or_none(event, "part")
        encoded_item_id: Final = ResponsesAPIRequestUtils._reasoning_event_item_id(
            event_type,
            part.get("type") if _is_object_dict(part) else attribute_or_none(part, "type"),
            attribute_or_none(event, "item_id"),
            model_id,
        )
        return event if encoded_item_id is None else event.model_copy(update={"item_id": encoded_item_id})

    @staticmethod
    def affinity_encoded_stream_event(event: Mapping[str, object], model_id: str) -> dict[str, object] | None:
        """The JSON stream event with the ids and wrapped content the final response carries, or ``None``."""
        event_type: Final = event.get("type")
        item: Final = event.get("item")
        if isinstance(event_type, str) and event_type in _OUTPUT_ITEM_EVENT_TYPES and _is_object_dict(item):
            item_updates: Final = ResponsesAPIRequestUtils._affinity_item_updates(
                item.get("type"), item.get("id"), item.get("encrypted_content"), model_id
            )
            return {**event, "item": {**item, **item_updates}} if item_updates else None
        part: Final = event.get("part")
        encoded_item_id: Final = ResponsesAPIRequestUtils._reasoning_event_item_id(
            event_type, part.get("type") if _is_object_dict(part) else None, event.get("item_id"), model_id
        )
        return None if encoded_item_id is None else {**event, "item_id": encoded_item_id}

    @staticmethod
    def wrap_encrypted_content_with_model_id(encrypted_content: str, model_id: object) -> str:
        """Wrap encrypted_content with model_id metadata for affinity routing.

        When Codex or other clients send items with encrypted_content but no ID,
        we encode the model_id directly into the encrypted_content itself.

        Format: ``litellm_enc:{base64("model_id:{model_id}")};{original_encrypted_content}``
        """
        metadata: Final = f"model_id:{model_id}"
        encoded_metadata: Final = base64.b64encode(metadata.encode("utf-8")).decode("utf-8")
        return f"litellm_enc:{encoded_metadata};{encrypted_content}"

    _wrap_encrypted_content_with_model_id = wrap_encrypted_content_with_model_id

    @staticmethod
    def unwrap_encrypted_content_with_model_id(
        wrapped_content: str,
    ) -> tuple[str | None, str]:
        """Unwrap encrypted_content to extract model_id and original content.

        Returns:
            Tuple of (model_id, original_encrypted_content).
            If not wrapped, returns (None, original_content).
        """
        if not wrapped_content.startswith("litellm_enc:"):
            return None, wrapped_content

        try:
            # Split on first ";" to separate metadata from content
            parts: Final = wrapped_content.split(";", 1)
            if len(parts) < 2:
                return None, wrapped_content

            metadata_b64 = parts[0].replace("litellm_enc:", "")
            original_content: Final = parts[1]

            # Restore padding if needed
            missing: Final = len(metadata_b64) % 4
            if missing:
                metadata_b64 += "=" * (4 - missing)

            decoded_metadata: Final = base64.b64decode(metadata_b64.encode("utf-8")).decode("utf-8")
            model_id: Final = decoded_metadata.replace("model_id:", "")
            return model_id, original_content
        except Exception:
            return None, wrapped_content

    _unwrap_encrypted_content_with_model_id = unwrap_encrypted_content_with_model_id

    @staticmethod
    def _update_encrypted_content_item_ids_in_response(
        response: Union["ResponsesAPIResponse", dict[str, object]],
        model_id: object,
    ) -> Union["ResponsesAPIResponse", dict[str, object]]:
        """Rewrite item IDs for reasoning, compaction and other output items that contain ``encrypted_content``.

        Encodes ``model_id`` into the item ID so that follow-up requests can be
        routed back to the originating deployment without any cache lookup.

        For items without an ID (e.g., from Codex), encodes model_id directly
        into the encrypted_content itself.
        """
        if not model_id:
            return response

        output: object = None
        if isinstance(response, dict):
            output = response.get("output")
        else:
            output = getattr(response, "output", None)

        items: Final = as_object_list(output)
        if items is None:
            return response

        for item in items:
            if _is_object_dict(item):
                item.update(
                    ResponsesAPIRequestUtils._affinity_item_updates(
                        item.get("type"), item.get("id"), item.get("encrypted_content"), model_id
                    )
                )
                content: Final = item.get("content")
                if isinstance(content, list):
                    for block in content:
                        if _is_object_dict(block):
                            block_encrypted: Final = block.get("encrypted_content")
                            if isinstance(block_encrypted, str) and block_encrypted:
                                block["encrypted_content"] = (
                                    ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                                        block_encrypted, model_id
                                    )
                                )
                continue
            for key, value in ResponsesAPIRequestUtils._affinity_item_updates(
                attribute_or_none(item, "type"),
                attribute_or_none(item, "id"),
                attribute_or_none(item, "encrypted_content"),
                model_id,
            ).items():
                try:
                    setattr(item, key, value)
                except AttributeError:
                    pass

        return response

    @staticmethod
    def restore_encrypted_content_item_ids_in_input(request_input: _RequestInputT) -> _RequestInputT:
        """Decode litellm-encoded item IDs in request input back to original IDs.

        Called before forwarding the request to the upstream provider so the
        provider receives the original item IDs and unwrapped encrypted_content.

        Handles both:
        1. Items with encoded IDs (encitem_...)
        2. Items with wrapped encrypted_content (litellm_enc:...)
        """
        if not isinstance(request_input, list):
            return request_input

        for item in request_input:
            if isinstance(item, dict):
                item_id = item.get("id")
                if item_id and isinstance(item_id, str):
                    decoded = ResponsesAPIRequestUtils.decode_encrypted_item_id(item_id)
                    if decoded:
                        item["id"] = decoded["item_id"]

                encrypted_content = item.get("encrypted_content")
                if encrypted_content and isinstance(encrypted_content, str):
                    (
                        _,
                        unwrapped,
                    ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(encrypted_content)
                    if unwrapped != encrypted_content:
                        item["encrypted_content"] = unwrapped

                content = item.get("content")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict):
                            block_encrypted = block.get("encrypted_content")
                            if block_encrypted and isinstance(block_encrypted, str):
                                _, block_unwrapped = (
                                    ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(block_encrypted)
                                )
                                if block_unwrapped != block_encrypted:
                                    block["encrypted_content"] = block_unwrapped

        return request_input

    _restore_encrypted_content_item_ids_in_input = restore_encrypted_content_item_ids_in_input

    @staticmethod
    def strip_encrypted_reasoning_from_input(
        request_input: object,
        *,
        should_strip: Callable[[Mapping[str, object]], bool] | None = None,
    ) -> None:
        """Drop reasoning items the routed deployment cannot decrypt, keeping their readable summary.

        Mutates ``request_input`` in place: the router's fallback snapshot shares this
        list object, so a rebound list would replay the stripped items on the fallback hop.
        """
        if not isinstance(request_input, list):
            return
        items: Final = cast(list[object], request_input)  # cast-ok: untyped client json
        stripped: Final = tuple(
            ResponsesAPIRequestUtils._stripped_input_item(item, should_strip) for item in items
        )
        items[:] = (item for item in stripped if item is not None)

    @staticmethod
    def _stripped_input_item(
        item: object,
        should_strip: Callable[[Mapping[str, object]], bool] | None,
    ) -> object:
        reasoning: Final = ResponsesAPIRequestUtils._encrypted_reasoning_item(item)
        if reasoning is not None:
            if should_strip is None or should_strip(reasoning):
                return ResponsesAPIRequestUtils.readable_reasoning(reasoning)
            return item
        if not isinstance(item, dict) or not ResponsesAPIRequestUtils._carries_encrypted_content(item):
            return item
        mapping: Final = cast(Mapping[str, object], item)  # cast-ok: untyped client json
        if should_strip is not None and not should_strip(mapping):
            return item
        return ResponsesAPIRequestUtils._item_without_encrypted_content(item)

    @staticmethod
    def _carries_encrypted_content(item: Mapping[str, object]) -> bool:
        if item.get("encrypted_content"):
            return True
        content: Final = item.get("content")
        return isinstance(content, list) and any(
            isinstance(block, dict) and bool(block.get("encrypted_content")) for block in content
        )

    @staticmethod
    def _item_without_encrypted_content(item: dict[str, object]) -> dict[str, object] | None:
        """The item with top-level and nested ``encrypted_content`` removed, or ``None`` when
        nothing readable remains (e.g. a compaction item, or an agent_message whose only
        content block was encrypted)."""
        kept: Final[dict[str, object]] = {  # mutable-ok: request item rebuilt without the undecryptable keys
            key: value for key, value in item.items() if key != "encrypted_content"
        }
        content: Final = kept.get("content")
        if isinstance(content, list):
            kept_blocks: Final = [
                {key: value for key, value in block.items() if key != "encrypted_content"}
                if isinstance(block, dict) and block.get("encrypted_content") and block.get("type") != "encrypted_content"
                else block
                for block in content
                if not (
                    isinstance(block, dict)
                    and block.get("type") == "encrypted_content"
                    and block.get("encrypted_content")
                )
            ]
            kept["content"] = kept_blocks
            if kept_blocks:
                return kept
        elif isinstance(content, str) and content.strip():
            return kept
        readable_keys: Final = set(kept) - {"type", "id", "role", "status", "content", "author", "recipient"}
        return kept if readable_keys else None

    @staticmethod
    def _encrypted_reasoning_item(item: object) -> Mapping[str, object] | None:
        if isinstance(item, BaseModel):
            return ResponsesAPIRequestUtils._encrypted_reasoning_item(item.model_dump(exclude_none=True, mode="json"))
        if not isinstance(item, dict):
            return None
        reasoning: Final = cast(Mapping[str, object], item)  # cast-ok: untyped client json
        if reasoning.get("type") != "reasoning" or not reasoning.get("encrypted_content"):
            return None
        return reasoning

    @staticmethod
    def readable_reasoning(reasoning: Mapping[str, object]) -> Mapping[str, object] | None:
        readable: Final = any(
            ResponsesAPIRequestUtils._has_readable_text(reasoning.get(key)) for key in ("summary", "content")
        )
        if not readable:
            return None
        kept: Final[dict[str, object]] = {  # mutable-ok: request item rebuilt without the undecryptable keys
            key: value for key, value in reasoning.items() if key not in _REASONING_FIELDS_ONLY_ITS_ORIGIN_RESOLVES
        }
        return kept

    @staticmethod
    def _has_readable_text(value: object) -> bool:
        """A reasoning item's ``summary``/``content`` carries readable text: a non-empty string, or a
        list holding at least one block with a non-empty ``text`` field (summary_text / output_text)."""
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, list):
            return any(
                isinstance(block, dict) and bool(cast(Mapping[str, object], block).get("text"))  # cast-ok: untyped json
                for block in value
            )
        return False

    @staticmethod
    def _build_responses_api_response_id(
        custom_llm_provider: str | None,
        model_id: object,
        response_id: str,
    ) -> str:
        """Build the responses_api_response_id"""
        assembled_id: Final[str] = str(SpecialEnums.LITELLM_MANAGED_RESPONSE_COMPLETE_STR.value).format(
            custom_llm_provider, model_id, response_id
        )
        base64_encoded_id: Final[str] = base64.b64encode(assembled_id.encode("utf-8")).decode("utf-8")
        return f"resp_{base64_encoded_id}"

    @staticmethod
    def decode_responses_api_response_id(
        response_id: str,
    ) -> DecodedResponseId:
        """
        Decode the responses_api_response_id

        Returns:
            DecodedResponseId: Structured tuple with custom_llm_provider, model_id, and response_id
        """
        try:
            # Remove prefix and decode
            cleaned_id: Final = response_id.replace("resp_", "")
            decoded_id: Final = base64.b64decode(cleaned_id.encode("utf-8")).decode("utf-8")

            # Parse components using known prefixes
            if ";" not in decoded_id:
                return DecodedResponseId(
                    custom_llm_provider=None,
                    model_id=None,
                    response_id=response_id,
                )

            parts: Final = decoded_id.split(";")

            # Format: litellm:custom_llm_provider:{};model_id:{};response_id:{}
            custom_llm_provider = None
            model_id = None

            if len(parts) >= 3:  # Full format with custom_llm_provider, model_id, and response_id
                custom_llm_provider_part: Final = parts[0]
                model_id_part: Final = parts[1]
                response_part: Final = parts[2]

                custom_llm_provider = custom_llm_provider_part.replace("litellm:custom_llm_provider:", "")
                model_id = model_id_part.replace("model_id:", "")
                decoded_response_id = response_part.replace("response_id:", "")
            else:
                decoded_response_id = response_id

            return DecodedResponseId(
                custom_llm_provider=custom_llm_provider,
                model_id=model_id,
                response_id=decoded_response_id,
            )
        except ValueError:
            return DecodedResponseId(
                custom_llm_provider=None,
                model_id=None,
                response_id=response_id,
            )
        except Exception as e:
            verbose_logger.debug("Error decoding response_id '%s': %s", response_id, e)
            return DecodedResponseId(
                custom_llm_provider=None,
                model_id=None,
                response_id=response_id,
            )

    _decode_responses_api_response_id = decode_responses_api_response_id

    @staticmethod
    def _is_litellm_encoded_response_id(response_id: str) -> bool:
        decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id)
        return (
            decoded_response_id.get("model_id") is not None
            or decoded_response_id.get("custom_llm_provider") is not None
        )

    @staticmethod
    def get_model_id_from_response_id(response_id: str | None) -> str | None:
        """Get the model_id from the response_id"""
        if response_id is None:
            return None
        decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id)
        return decoded_response_id.get("model_id") or None

    @staticmethod
    def decode_previous_response_id_to_original_previous_response_id(
        previous_response_id: str,
    ) -> str:
        """
        Decode the previous_response_id to the original previous_response_id

        Why?
            - LiteLLM encodes the `custom_llm_provider` and `model_id` into the `previous_response_id` this helps with maintaining session consistency when load balancing multiple deployments of the same model.
            - We cannot send the litellm encoded b64 to the upstream llm api, hence we decode it to the original `previous_response_id`

        Args:
            previous_response_id: The previous_response_id to decode

        Returns:
            The original previous_response_id
        """
        decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(previous_response_id)
        return decoded_response_id.get("response_id", previous_response_id)

    @staticmethod
    def build_container_id(
        custom_llm_provider: str | None,
        model_id: object,
        container_id: str,
    ) -> str:
        """Build a managed container ID with provider and model info encoded.

        Format: cntr_{base64("litellm:custom_llm_provider:{provider};model_id:{model};container_id:{original}")}
        """
        # Avoid serializing Python None as the literal string "None" (breaks router affinity).
        provider_part: Final = "" if custom_llm_provider is None else custom_llm_provider
        model_part: Final = "" if model_id is None else model_id
        assembled_id = f"litellm:custom_llm_provider:{provider_part};model_id:{model_part};container_id:{container_id}"
        base64_encoded_id: Final = base64.b64encode(assembled_id.encode("utf-8")).decode("utf-8")
        return f"cntr_{base64_encoded_id}"

    _build_container_id = build_container_id

    @staticmethod
    def decode_container_id(container_id: str) -> DecodedResponseId:
        """Decode a managed container ID to extract provider, model, and original container ID.

        Returns:
            DecodedResponseId with custom_llm_provider, model_id, and response_id (original container_id)
        """
        try:
            # If it doesn't start with cntr_, it's not a managed ID
            if not container_id.startswith("cntr_"):
                return DecodedResponseId(
                    custom_llm_provider=None,
                    model_id=None,
                    response_id=container_id,
                )

            # Remove prefix and decode
            cleaned_id: Final = container_id.replace("cntr_", "")
            decoded_id: Final = base64.b64decode(cleaned_id.encode("utf-8")).decode("utf-8")

            # Parse components using regex to handle semicolons in the container_id
            if not decoded_id.startswith("litellm:"):
                return DecodedResponseId(
                    custom_llm_provider=None,
                    model_id=None,
                    response_id=container_id,
                )

            # Use regex to extract the three parts, allowing semicolons in container_id
            # Format: litellm:custom_llm_provider:{provider};model_id:{model};container_id:{container}
            # * for provider/model allows empty segments (missing router model_id).
            pattern: Final = r"^litellm:custom_llm_provider:([^;]*);model_id:([^;]*);container_id:(.+)$"
            match: Final = re.match(pattern, decoded_id)

            if not match:
                return DecodedResponseId(
                    custom_llm_provider=None,
                    model_id=None,
                    response_id=container_id,
                )

            raw_provider: Final = match.group(1)
            raw_model_id: Final = match.group(2)
            custom_llm_provider: Final = None if raw_provider in ("", "None") else raw_provider
            model_id: Final = None if raw_model_id in ("", "None") else raw_model_id
            original_container_id: Final = match.group(3)

            return DecodedResponseId(
                custom_llm_provider=custom_llm_provider,
                model_id=model_id,
                response_id=original_container_id,
            )
        except Exception as e:
            verbose_logger.debug("Error decoding container_id '%s': %s", container_id, e)
            return DecodedResponseId(
                custom_llm_provider=None,
                model_id=None,
                response_id=container_id,
            )

    _decode_container_id = decode_container_id

    @staticmethod
    def decode_container_id_to_original(container_id: str) -> str:
        """Decode a managed container ID to get the original provider-issued ID.

        This is used when making upstream API calls - we need to send the original
        container ID that the provider issued, not our encoded version.
        """
        decoded: Final = ResponsesAPIRequestUtils.decode_container_id(container_id)
        return decoded.get("response_id", container_id)

    @staticmethod
    def encode_container_ids_in_annotations(
        annotations: object,
        custom_llm_provider: str | None,
        model_id: object,
    ) -> None:
        """Encode ``container_id`` on each annotation (e.g. ``container_file_citation``)."""
        if not annotations or not _is_object_sequence(annotations):
            return
        for ann in annotations:
            ResponsesAPIRequestUtils.encode_container_id_on_output_item(
                ann,
                custom_llm_provider,
                model_id,
            )

    _encode_container_ids_in_annotations = encode_container_ids_in_annotations

    @staticmethod
    def _encode_container_ids_in_message_content(
        content: object,
        custom_llm_provider: str | None,
        model_id: object,
    ) -> None:
        """Walk message ``content`` parts and encode citation ``container_id`` values."""
        if not content:
            return
        if _is_object_sequence(content):
            for part in content:
                if _is_object_dict(part):
                    ResponsesAPIRequestUtils.encode_container_ids_in_annotations(
                        part.get("annotations"),
                        custom_llm_provider,
                        model_id,
                    )
                else:
                    ResponsesAPIRequestUtils.encode_container_ids_in_annotations(
                        getattr(part, "annotations", None),
                        custom_llm_provider,
                        model_id,
                    )

    @staticmethod
    def encode_container_id_on_output_item(
        item: object,
        custom_llm_provider: str | None,
        model_id: object,
    ) -> None:
        """Mutate one output item (dict or object): wrap raw ``container_id`` as LiteLLM-managed.

        Handles top-level ``container_id`` and nested ``code_interpreter_call.container_id``
        (some wire payloads nest the tool call). Used by non-streaming responses and by
        streaming ``response.output_item.*`` events so UIs see managed IDs incrementally.

        For ``message`` items, also encodes ``container_id`` inside
        ``content[].annotations`` (``container_file_citation``), which is what clients use
        to fetch generated files.
        """
        if item is None:
            return

        def _maybe_encode(container_id: str) -> str | None:
            decoded: Final = ResponsesAPIRequestUtils.decode_container_id(container_id)
            if decoded.get("custom_llm_provider") is not None:
                return None
            return ResponsesAPIRequestUtils.build_container_id(
                custom_llm_provider=custom_llm_provider,
                model_id=model_id,
                container_id=container_id,
            )

        if _is_object_dict(item):
            cid: Final = item.get("container_id")
            if isinstance(cid, str):
                enc = _maybe_encode(cid)
                if enc is not None:
                    item["container_id"] = enc  # rebind-ok: this helper's contract is to rewrite the item in place
            nested: Final = item.get("code_interpreter_call")
            if _is_object_dict(nested):
                nc: Final = nested.get("container_id")
                if isinstance(nc, str):
                    enc = _maybe_encode(nc)
                    if enc is not None:
                        nested["container_id"] = enc
            if item.get("type") == "message":
                ResponsesAPIRequestUtils._encode_container_ids_in_message_content(
                    item.get("content"),
                    custom_llm_provider,
                    model_id,
                )
            return

        cid_attr: Final = getattr(item, "container_id", None)
        if isinstance(cid_attr, str):
            enc = _maybe_encode(cid_attr)
            if enc is not None:
                try:
                    setattr(item, "container_id", enc)
                except Exception:
                    verbose_logger.debug(
                        "Could not set container_id on streaming output item",
                        exc_info=True,
                    )

        nested_obj: Final[object] = getattr(item, "code_interpreter_call", None)
        if nested_obj is not None:
            ResponsesAPIRequestUtils.encode_container_id_on_output_item(
                nested_obj,
                custom_llm_provider,
                model_id,
            )

        if getattr(item, "type", None) == "message":
            ResponsesAPIRequestUtils._encode_container_ids_in_message_content(
                getattr(item, "content", None),
                custom_llm_provider,
                model_id,
            )

    _encode_container_id_on_output_item = encode_container_id_on_output_item

    @staticmethod
    def _collect_container_ids_from_annotations(
        annotations: object,
        collected: set[str],
    ) -> None:
        if not annotations or not _is_object_sequence(annotations):
            return
        for ann in annotations:
            ResponsesAPIRequestUtils._collect_container_ids_from_output_item(ann, collected)

    @staticmethod
    def _collect_container_ids_from_message_content(
        content: object,
        collected: set[str],
    ) -> None:
        if not content:
            return
        if _is_object_sequence(content):
            for part in content:
                if _is_object_dict(part):
                    ResponsesAPIRequestUtils._collect_container_ids_from_annotations(
                        part.get("annotations"),
                        collected,
                    )
                else:
                    ResponsesAPIRequestUtils._collect_container_ids_from_annotations(
                        getattr(part, "annotations", None),
                        collected,
                    )

    @staticmethod
    def _collect_container_ids_from_output_item(
        item: object,
        collected: set[str],
    ) -> None:
        """Collect managed or raw ``container_id`` values from one output item."""
        if item is None:
            return

        if _is_object_dict(item):
            cid: Final = item.get("container_id")
            if isinstance(cid, str) and cid:
                collected.add(cid)
            nested: Final = item.get("code_interpreter_call")
            if _is_object_dict(nested):
                nc: Final = nested.get("container_id")
                if isinstance(nc, str) and nc:
                    collected.add(nc)
            if item.get("type") == "message":
                ResponsesAPIRequestUtils._collect_container_ids_from_message_content(
                    item.get("content"),
                    collected,
                )
            return

        cid_attr: Final = getattr(item, "container_id", None)
        if isinstance(cid_attr, str) and cid_attr:
            collected.add(cid_attr)

        nested_obj: Final[object] = getattr(item, "code_interpreter_call", None)
        if nested_obj is not None:
            ResponsesAPIRequestUtils._collect_container_ids_from_output_item(nested_obj, collected)

        if getattr(item, "type", None) == "message":
            ResponsesAPIRequestUtils._collect_container_ids_from_message_content(
                getattr(item, "content", None),
                collected,
            )

    @staticmethod
    def collect_container_ids_from_responses_response(response: object) -> list[str]:
        """Return unique container IDs referenced in a Responses API payload."""
        if response is None:
            return []

        if isinstance(response, dict):
            output = response.get("output", [])
        else:
            output = getattr(response, "output", []) or []

        collected: Final[set[str]] = set()
        if output:
            for item in output:
                ResponsesAPIRequestUtils._collect_container_ids_from_output_item(item, collected)
        return list(collected)

    @staticmethod
    def _update_container_ids_in_response(
        responses_api_response: ResponsesAPIResponse | dict[str, object],
        custom_llm_provider: str | None,
        litellm_metadata: Mapping[str, object] | None = None,
    ) -> ResponsesAPIResponse | dict[str, object]:
        """Encode container IDs in the response output with provider/model info.

        This walks through all output items and encodes any container_id fields
        so that follow-up container API calls can auto-route to the correct provider.
        """
        litellm_metadata = litellm_metadata or {}
        model_info: Final = litellm_metadata.get("model_info") or _NO_MODEL_INFO
        model_id: Final = require_attributes(model_info, _LooksUpById, "get").get("id")

        # Get the output list
        output: Final = (
            responses_api_response.get("output", [])
            if isinstance(responses_api_response, dict)
            else attribute_or_none(responses_api_response, "output")
        )

        if not output:
            return responses_api_response

        for item in iter_items(output):
            ResponsesAPIRequestUtils.encode_container_id_on_output_item(
                item=item,
                custom_llm_provider=custom_llm_provider,
                model_id=model_id,
            )

        return responses_api_response

    @staticmethod
    def convert_text_format_to_text_param(
        text_format: type["BaseModel"] | dict | None,
        text: Optional["ResponseText"] = None,
    ) -> Optional["ResponseText"]:
        """
        Convert text_format parameter to text parameter for the responses API.

        Args:
            text_format: Pydantic model class or dict to convert to response format
            text: Existing text parameter (if provided, text_format is ignored)

        Returns:
            ResponseText object with the converted format, or None if conversion fails
        """
        if text_format is not None and text is None:
            from litellm.llms.base_llm.base_utils import type_to_response_format_param

            # Convert Pydantic model to response format
            response_format: Final = type_to_response_format_param(text_format)
            if response_format is not None:
                # Create ResponseText object with the format
                # The responses API expects the format to have name at the top level
                text = {
                    "format": {
                        "type": response_format["type"],
                        "name": response_format["json_schema"]["name"],
                        "schema": response_format["json_schema"]["schema"],
                        "strict": response_format["json_schema"]["strict"],
                    }
                }
                return text
        return text

    @staticmethod
    def mcp_raw_headers(
        secret_fields: Mapping[str, Any] | None, mcp_auth: "UserAPIKeyAuth | None"
    ) -> dict[str, str] | None:  # mutable-ok: callers merge per-tool headers into the returned headers
        from litellm.proxy.mcp_server.mcp_server_manager import without_admission_authorization

        raw_headers: Final[Mapping[str, str] | None] = (
            secret_fields.get("raw_headers") if secret_fields and isinstance(secret_fields, Mapping) else None
        )
        return dict(without_admission_authorization(raw_headers, mcp_auth)) if raw_headers else None

    @staticmethod
    def extract_mcp_headers_from_request(
        secret_fields: Mapping[str, object] | None,
        tools: Iterable[object] | None,
        mcp_auth: "UserAPIKeyAuth | None" = None,
    ) -> tuple[
        str | None,
        dict[str, dict[str, str]] | None,
        dict[str, str] | None,
        dict[str, str] | None,
    ]:
        """
        Extract MCP auth headers from the request to pass to MCP server.
        Headers from tools.headers in request body should be passed to MCP server.
        """
        from starlette.datastructures import Headers

        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        # Extract headers from secret_fields which contains the original request headers
        raw_headers_from_request: dict[str, str] | None = ResponsesAPIRequestUtils.mcp_raw_headers(
            secret_fields, mcp_auth
        )

        # Extract MCP-specific headers using MCPRequestHandler methods
        mcp_auth_header: str | None = None
        mcp_server_auth_headers: dict[str, dict[str, str]] | None = None
        oauth2_headers: dict[str, str] | None = None

        if raw_headers_from_request:
            headers_obj: Final = Headers(raw_headers_from_request)
            mcp_auth_header = (  # rebind-ok: pre-existing rebinding on a rename-only line
                MCPRequestHandler.get_mcp_auth_header_from_headers(headers_obj)
            )
            mcp_server_auth_headers = (  # rebind-ok: pre-existing rebinding on a rename-only line
                MCPRequestHandler.get_mcp_server_auth_headers_from_headers(headers_obj)
            )
            oauth2_headers = (  # rebind-ok: pre-existing rebinding on a rename-only line
                MCPRequestHandler.get_oauth2_headers_from_headers(headers_obj)
            )

        if tools:
            for tool in tools:
                if isinstance(tool, dict) and tool.get("type") == "mcp":
                    tool_headers = tool.get("headers", {})
                    if tool_headers and isinstance(tool_headers, dict):
                        # Merge tool headers into mcp_server_auth_headers
                        # Extract server-specific headers from tool.headers
                        headers_obj_from_tool = Headers(tool_headers)
                        tool_mcp_server_auth_headers = MCPRequestHandler.get_mcp_server_auth_headers_from_headers(
                            headers_obj_from_tool
                        )
                        if tool_mcp_server_auth_headers:
                            if mcp_server_auth_headers is None:
                                mcp_server_auth_headers = {}
                            # Merge the headers from tool into existing headers
                            for (
                                server_alias,
                                headers_dict,
                            ) in tool_mcp_server_auth_headers.items():
                                if server_alias not in mcp_server_auth_headers:
                                    mcp_server_auth_headers[server_alias] = {}
                                mcp_server_auth_headers[server_alias].update(headers_dict)
                        # Also merge raw headers (non-prefixed headers from tool.headers)
                        if raw_headers_from_request is None:
                            raw_headers_from_request = {}
                        raw_headers_from_request.update(tool_headers)

        return (
            mcp_auth_header,
            mcp_server_auth_headers,
            oauth2_headers,
            raw_headers_from_request,
        )


_CHAT_COMPLETION_ID_PREFIX: Final = "chatcmpl-"


def answered_by_the_chat_bridge(response_id: object) -> bool:
    return isinstance(
        response_id, str
    ) and ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(response_id).startswith(
        _CHAT_COMPLETION_ID_PREFIX
    )


_RESPONSES_API_ID_PREFIX: Final = "resp_"


def held_by_a_provider(response_id: str) -> bool:
    from litellm.utils import ProviderConfigManager

    decoded: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id)
    original: Final = decoded.get("response_id", response_id)
    provider: Final = decoded.get("custom_llm_provider")
    return original.startswith(_RESPONSES_API_ID_PREFIX) or (
        provider is not None
        and not original.startswith(_CHAT_COMPLETION_ID_PREFIX)
        and ProviderConfigManager.get_provider_responses_api_config(provider=provider) is not None
    )


class ResponseAPILoggingUtils:
    @staticmethod
    def is_response_api_usage(usage: Mapping[str, object] | ResponseAPIUsage) -> bool:
        """returns True if usage is from OpenAI Response API"""
        if isinstance(usage, ResponseAPIUsage):
            return True
        if "input_tokens" in usage and "output_tokens" in usage:
            return True
        return False

    _is_response_api_usage = is_response_api_usage

    @staticmethod
    def usage_with_missing_counts_filled(
        usage: object, estimate: Callable[[], ResponseAPIUsage]
    ) -> ResponseAPIUsage | None:
        fields: Final = as_str_mapping(usage)
        if fields is None or not ResponseAPILoggingUtils.is_response_api_usage(fields):
            return None
        counts: Final = _filled_counts(_known_counts(fields), estimate)
        return _usage_keeping_valid_fields({**fields, **_token_details(fields), **counts})

    @staticmethod
    def usage_counts_need_estimate(usage: object) -> bool:
        fields: Final = as_str_mapping(usage)
        if fields is None or not ResponseAPILoggingUtils.is_response_api_usage(fields):
            return False
        known: Final = _known_counts(fields)
        return known.input_tokens is None or known.output_tokens is None

    @staticmethod
    def transform_response_api_usage_to_chat_usage(
        usage_input: Mapping[str, object] | ResponseAPIUsage | Usage | None,
    ) -> Usage:
        """
        Transforms ResponseAPIUsage or ImageUsage to a Usage object.

        Both have the same spec with input_tokens, output_tokens, and
        input_tokens_details (text_tokens, image_tokens).

        Usage inputs are returned as-is so re-running this helper never drops
        fields. Non-standard provider fields (e.g. xAI's
        server_side_tool_usage_details) are carried onto the returned Usage so
        provider cost calculators can read them after normalization.
        """
        if usage_input is None:
            return Usage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            )
        if isinstance(usage_input, Usage):
            return usage_input
        if isinstance(usage_input, dict) and not ResponseAPILoggingUtils.is_response_api_usage(usage_input):
            return Usage(**usage_input)
        response_api_usage: ResponseAPIUsage
        if isinstance(usage_input, dict):
            usage_input = dict(usage_input)  # shallow copy; avoid mutating caller
            # Realtime *_token_details → *_tokens_details when unset.
            if usage_input.get("input_tokens_details") is None and "input_token_details" in usage_input:
                usage_input["input_tokens_details"] = usage_input["input_token_details"]
            if usage_input.get("output_tokens_details") is None and "output_token_details" in usage_input:
                usage_input["output_tokens_details"] = usage_input["output_token_details"]
            if usage_input.get("total_tokens") is None:
                input_tokens: Final = usage_input.get("input_tokens")
                output_tokens: Final = usage_input.get("output_tokens")
                if isinstance(input_tokens, int) and isinstance(output_tokens, int):
                    usage_input["total_tokens"] = input_tokens + output_tokens
            response_api_usage = ResponseAPIUsage(**usage_input)
        else:
            response_api_usage = usage_input
        prompt_tokens: Final[int] = response_api_usage.input_tokens or 0
        completion_tokens: Final[int] = response_api_usage.output_tokens or 0
        prompt_tokens_details: Final = (
            _prompt_tokens_details_wrapper(response_api_usage.input_tokens_details)
            if response_api_usage.input_tokens_details
            else None
        )
        completion_tokens_details: CompletionTokensDetailsWrapper | None = None
        output_tokens_details: Final[OutputTokensDetails | None] = getattr(
            response_api_usage, "output_tokens_details", None
        )
        if output_tokens_details:
            reasoning_tokens: Final = _output_token_detail(output_tokens_details, "reasoning_tokens")
            image_tokens: Final = _output_token_detail(output_tokens_details, "image_tokens")
            audio_tokens: Final = _output_token_detail(output_tokens_details, "audio_tokens")
            video_tokens: Final = _output_token_detail(output_tokens_details, "video_tokens")
            reported_text_tokens: Final = _output_token_detail(output_tokens_details, "text_tokens")
            completion_tokens_details = CompletionTokensDetailsWrapper(
                reasoning_tokens=reasoning_tokens,
                image_tokens=image_tokens,
                text_tokens=None
                if reported_text_tokens is None
                else text_tokens_without_nested_reasoning(
                    completion_tokens=completion_tokens,
                    text_tokens=reported_text_tokens,
                    reasoning_tokens=reasoning_tokens or 0,
                    other_modality_tokens=(audio_tokens or 0) + (image_tokens or 0) + (video_tokens or 0),
                ),
                audio_tokens=audio_tokens,
                video_tokens=video_tokens,
            )

        extra_usage_fields: Final = _UsageExtraFields(
            **{
                key: value
                for key, value in (as_str_mapping(response_api_usage.model_extra) or {}).items()
                if key
                not in (
                    "input_token_details",
                    "output_token_details",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "prompt_tokens_details",
                    "completion_tokens_details",
                )
            }
        )
        chat_usage: Final = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=prompt_tokens_details,
            completion_tokens_details=completion_tokens_details,
            **extra_usage_fields,
        )

        # Preserve cost attribute if it exists on ResponseAPIUsage
        if hasattr(response_api_usage, "cost") and response_api_usage.cost is not None:
            setattr(chat_usage, "cost", response_api_usage.cost)

        return chat_usage

    _transform_response_api_usage_to_chat_usage = transform_response_api_usage_to_chat_usage


def auto_reasoning_summary(model: str, custom_llm_provider: object) -> ReasoningSummaryLevel:
    """The summary level the auto summary injects for a target, read from its Responses API config."""
    from litellm.utils import ProviderConfigManager

    try:
        provider: Final = (
            custom_llm_provider if isinstance(custom_llm_provider, str) else litellm.get_llm_provider(model=model)[1]
        )
    except litellm.exceptions.BadRequestError:
        return "detailed"
    responses_config: Final = ProviderConfigManager.get_provider_responses_api_config(
        provider, model.removeprefix(f"{provider}/")
    )
    return "detailed" if responses_config is None else responses_config.auto_reasoning_summary()


def ignores_persistent_reasoning(model: str, custom_llm_provider: str | None) -> bool:
    from litellm.utils import ProviderConfigManager

    if custom_llm_provider is None:
        return False
    responses_config: Final = ProviderConfigManager.get_provider_responses_api_config(
        custom_llm_provider, model.removeprefix(f"{custom_llm_provider}/")
    )
    return responses_config is not None and responses_config.ignores_unsupported_reasoning_fields()


def opt_in_auto_reasoning_summary(model: str | None, custom_llm_provider: object) -> ReasoningSummaryLevel | None:
    if not (litellm.reasoning_auto_summary or os.getenv("LITELLM_REASONING_AUTO_SUMMARY", "false").lower() == "true"):
        return None
    return "detailed" if model is None else auto_reasoning_summary(model, custom_llm_provider)


def reasoning_with_summary_default(
    reasoning: Mapping[str, object], summary_alias: object, model: str, custom_llm_provider: object
) -> Mapping[str, object]:
    if "summary" in reasoning:
        return {**reasoning}
    summary: Final = (
        summary_alias if summary_alias is not None else opt_in_auto_reasoning_summary(model, custom_llm_provider)
    )
    return {**reasoning} if summary is None else {**reasoning, "summary": summary}


def _openai_model_info(model: str) -> ModelInfo | None:
    from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

    model_info: Final = lookup_model_info_for_registration(model.removeprefix("responses/"), "openai")
    return None if isinstance(model_info, ModelInfoLookupMiss) else model_info


def _declared_values(values: Sequence[str] | None) -> frozenset[str | None] | None:
    return None if values is None else frozenset(values)


_REFUSABLE_REASONING_FIELDS: Final = frozenset({"mode", "context"})
_REFUSABLE_WITH_PERSISTENT_REASONING: Final = _REFUSABLE_REASONING_FIELDS | {"experimental"}


def _openai_reasoning_field_values(model: str) -> ReasoningFieldValues:
    model_info: Final = _openai_model_info(model)
    if model_info is None:
        return ANY_REASONING_FIELD_VALUES
    if not model_info.get("supports_reasoning"):
        return MappingProxyType({})
    return MappingProxyType(
        {
            "summary": REASONING_SUMMARY_VALUES,
            "mode": _declared_values(model_info.get("reasoning_modes")),
            "context": _declared_values(model_info.get("reasoning_contexts")),
            **_persistent_reasoning_values(model_info),
        }
    )


_CATALOG_REASONING_FIELDS: Final = (("mode", "reasoning_modes"), ("context", "reasoning_contexts"))


def _catalog_values(values: object) -> frozenset[str | None]:
    return frozenset(value for value in iter_items(values) if isinstance(value, str))


def _persistent_reasoning_values(row: Mapping[str, object]) -> Mapping[str, None]:
    return {"experimental": None} if row.get("supports_persistent_reasoning") is True else {}


def _declared_reasoning_values(row: Mapping[str, object] | None) -> Mapping[str, frozenset[str | None] | None]:
    if row is None:
        return {}
    return {
        **{
            field: _catalog_values(row[key])
            for field, key in _CATALOG_REASONING_FIELDS
            if isinstance(row.get(key), list)
        },
        **_persistent_reasoning_values(row),
    }


def _with_declared_reasoning_values(
    defaults: ReasoningFieldValues | None,
    model: str,
    custom_llm_provider: str,
    deployment_model_info: Mapping[str, object] | None,
) -> ReasoningFieldValues | None:
    catalog: Final = cast(Mapping[str, object], litellm.model_cost)  # cast-ok: read-only view of the legacy registry
    catalog_row: Final = as_str_mapping(catalog.get(f"{custom_llm_provider}/{model.removeprefix('responses/')}"))
    overrides: Final = {
        **_declared_reasoning_values(catalog_row),
        **_declared_reasoning_values(deployment_model_info),
    }
    if not overrides:
        return defaults
    return MappingProxyType({**(ANY_REASONING_FIELD_VALUES if defaults is None else defaults), **overrides})


def _is_version_number(part: str) -> bool:
    return part.isdigit() and len(part) <= 2


def _splits_a_version(parts: Sequence[str], end: int) -> bool:
    return end < len(parts) and _is_version_number(parts[end - 1]) and _is_version_number(parts[end])


def _hyphen_runs_longest_first(name: str) -> Iterator[str]:
    parts: Final = name.rsplit("/", 1)[-1].split("-")
    for length in range(len(parts), 0, -1):
        yield from (
            "-".join(parts[start : start + length])
            for start in range(len(parts) - length + 1)
            if not _splits_a_version(parts, start + length)
        )


def _openai_catalog_family(name: str) -> str | None:
    runs: Final = _hyphen_runs_longest_first(name)
    return next((run for run in runs if OpenAIGPTConfig.is_openai_catalog_model(run)), None)


def _openai_catalog_name(name: str) -> str | None:
    last_segment: Final = name.rsplit("/", 1)[-1]
    return last_segment if OpenAIGPTConfig.is_openai_catalog_model(last_segment) else None


def _openai_catalog_model(model: str, base_model: str | None, names_wrap_models: bool) -> str | None:
    find: Final = _openai_catalog_family if names_wrap_models else _openai_catalog_name
    families: Final = (find(name) for name in (base_model, model) if name)
    return next((family for family in families if family is not None), None)


def _known_reasoning_field_values(
    model: str, base_model: str | None, responses_config: BaseResponsesAPIConfig | None
) -> ReasoningFieldValues | None:
    declared: Final = None if responses_config is None else responses_config.reasoning_field_values()
    if declared is not None:
        return declared
    names_wrap_models: Final = responses_config is not None and responses_config.deployment_names_wrap_openai_models()
    catalog_model: Final = _openai_catalog_model(model, base_model, names_wrap_models)
    return None if catalog_model is None else _openai_reasoning_field_values(catalog_model)


def _guessed_reasoning_field_values(
    model: str, base_model: str | None, responses_config: BaseResponsesAPIConfig | None
) -> ReasoningFieldValues | None:
    known: Final = _known_reasoning_field_values(model, base_model, responses_config)
    if known is not None or responses_config is None:
        return known
    return responses_config.unresolved_model_reasoning_field_values(model)


def _accepts_reasoning_field(key: str, value: object, values_by_field: ReasoningFieldValues) -> bool:
    if key == "effort":
        return True
    if key not in values_by_field:
        return False
    allowed: Final = values_by_field[key]
    return allowed is None or (isinstance(value, str | None) and value in allowed)


def _accepted_reasoning(reasoning: Mapping[str, object], values_by_field: ReasoningFieldValues) -> Mapping[str, object]:
    return {key: value for key, value in reasoning.items() if _accepts_reasoning_field(key, value, values_by_field)}


def _additional_drop_paths(additional_drop_params: object) -> tuple[str, ...]:
    if additional_drop_params.__class__ is not list:
        return ()
    return tuple(path for path in iter_items(additional_drop_params) if isinstance(path, str))


@dataclass(frozen=True, slots=True)
class RefusedReasoningFields:
    refused: tuple[str, ...]


def raise_refused_reasoning_fields(
    refusal: RefusedReasoningFields, model: str, custom_llm_provider: str, param: str = "reasoning_effort"
) -> NoReturn:
    raise litellm.UnsupportedParamsError(
        message=(
            f"{custom_llm_provider} does not support parameters: "
            f"{[f'{param}.{key}' for key in refusal.refused]}, for model={model}. "
            "To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
        ),
        llm_provider=custom_llm_provider,
        model=model,
    )


@dataclass(frozen=True, slots=True)
class _ReasoningVerdict:
    accepted: Mapping[str, object]
    refused: tuple[str, ...]
    backend_stays_silent: bool


def _judge_reasoning(
    sent: Mapping[str, object],
    *,
    defaults: ReasoningFieldValues | None,
    model: str,
    custom_llm_provider: str,
    responses_config: BaseResponsesAPIConfig | None,
    deployment_model_info: Mapping[str, object] | None,
    collapses_to_effort: bool,
) -> _ReasoningVerdict:
    values_by_field: Final = _with_declared_reasoning_values(
        defaults, model, custom_llm_provider, deployment_model_info
    )
    accepted: Final = sent if values_by_field is None else _accepted_reasoning(sent, values_by_field)
    ignores_unsupported: Final = (
        responses_config is not None and responses_config.ignores_unsupported_reasoning_fields()
    )
    refusable: Final = (
        _REFUSABLE_REASONING_FIELDS
        if ignores_unsupported and not collapses_to_effort
        else _REFUSABLE_WITH_PERSISTENT_REASONING
    )
    return _ReasoningVerdict(
        accepted=accepted,
        refused=tuple(
            key for key, value in sent.items() if key in refusable and key not in accepted and value is not None
        ),
        backend_stays_silent=collapses_to_effort or ignores_unsupported,
    )


def native_reasoning(
    requested: Mapping[str, object],
    *,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
    responses_config: BaseResponsesAPIConfig | None,
    deployment_model_info: Mapping[str, object] | None,
    drop_params: bool,
) -> Mapping[str, object] | RefusedReasoningFields:
    verdict: Final = _judge_reasoning(
        requested,
        defaults=_known_reasoning_field_values(model, base_model, responses_config),
        model=model,
        custom_llm_provider=custom_llm_provider,
        responses_config=responses_config,
        deployment_model_info=deployment_model_info,
        collapses_to_effort=False,
    )
    if not verdict.refused:
        return requested
    if drop_params:
        return {key: value for key, value in requested.items() if key not in verdict.refused}
    return RefusedReasoningFields(verdict.refused) if verdict.backend_stays_silent else requested


def bridged_effort_after_drops(
    requested: Mapping[str, object], additional_drop_params: object
) -> Mapping[str, object] | None:
    drop_paths: Final = _additional_drop_paths(additional_drop_params)
    if "reasoning_effort" in drop_paths:
        return None
    return (
        as_str_mapping(
            _apply_nested_drop_params({"reasoning_effort": {**requested}}, list(drop_paths)).get("reasoning_effort")
        )
        or {}
    )


def bridge_reasoning(
    *,
    requested: Mapping[str, object],
    effort_kept: bool,
    summary_alias: object,
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
    api_base: str | None,
    deployment_model_info: Mapping[str, object] | None,
    drop_params: bool,
    additional_drop_params: object,
    collapses_to_effort: bool = False,
) -> Mapping[str, object] | RefusedReasoningFields | None:
    kept: Final = requested if effort_kept else {key: value for key, value in requested.items() if key != "effort"}
    with_summary: Final = reasoning_with_summary_default(kept, summary_alias, model, custom_llm_provider)
    sent: Final = bridged_effort_after_drops(with_summary, additional_drop_params)
    if sent is None:
        return None
    from litellm.utils import ProviderConfigManager

    responses_config: Final = ProviderConfigManager.get_provider_responses_api_config(
        custom_llm_provider, model, api_base
    )
    verdict: Final = _judge_reasoning(
        sent,
        defaults=(
            _known_reasoning_field_values(model, base_model, responses_config)
            if collapses_to_effort
            else _guessed_reasoning_field_values(model, base_model, responses_config)
        ),
        model=model,
        custom_llm_provider=custom_llm_provider,
        responses_config=responses_config,
        deployment_model_info=deployment_model_info,
        collapses_to_effort=collapses_to_effort,
    )
    if verdict.refused and not drop_params and verdict.backend_stays_silent:
        return RefusedReasoningFields(verdict.refused)
    return (verdict.accepted if drop_params else sent) or None


def chat_reasoning_effort(
    *,
    requested: Mapping[str, object],
    model: str,
    base_model: str | None,
    custom_llm_provider: str,
    api_base: str | None,
    deployment_model_info: Mapping[str, object] | None,
    drop_params: bool,
    additional_drop_params: object,
) -> str | RefusedReasoningFields | None:
    checked: Final = bridge_reasoning(
        requested=requested,
        effort_kept=True,
        summary_alias=None,
        model=model,
        base_model=base_model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        deployment_model_info=deployment_model_info,
        drop_params=drop_params,
        additional_drop_params=additional_drop_params,
        collapses_to_effort=True,
    )
    if isinstance(checked, RefusedReasoningFields):
        return checked
    effort: Final = None if checked is None else checked.get("effort")
    return effort if isinstance(effort, str) else None
