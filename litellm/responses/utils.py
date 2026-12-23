import base64
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, reduce
from typing import (
    Any,
    Final,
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
from typing_extensions import TypeIs  # noqa: TID251  # narrows untyped wire payloads without a runtime conversion

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import allowed_openai_param_names, as_str_mapping
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_value, is_nested_path
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.types.llms.openai import (
    AllMessageValues,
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
    CompletionTokensDetailsWrapper,
    PromptTokensDetailsWrapper,
    SpecialEnums,
    Usage,
    text_tokens_without_nested_reasoning,
)


def _apply_nested_drop_params(params: dict[str, object], additional_drop_params: list[str] | None) -> dict[str, object]:
    nested_paths: Final = tuple(path for path in additional_drop_params or () if is_nested_path(path))
    return reduce(lambda acc, path: delete_nested_value(acc, path), nested_paths, params)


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


@dataclass(frozen=True, slots=True)
class _KnownCounts:
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None

    @property
    def need_estimate(self) -> bool:
        return self.input_tokens is None or self.output_tokens is None


def _valid_total(total: int | None, reported_input: int | None, reported_output: int | None) -> int | None:
    if total is None or any(count is not None and count > total for count in (reported_input, reported_output)):
        return None
    return total


def _reported_or_derived(reported: int | None, total: int | None, other: int | None) -> int | None:
    if reported is not None:
        return reported
    if total is None or other is None:
        return None
    return total - other


def _known_counts(usage: Mapping[str, object]) -> _KnownCounts:
    reported_input: Final = _token_count(usage.get("input_tokens"))
    reported_output: Final = _token_count(usage.get("output_tokens"))
    total: Final = _valid_total(_token_count(usage.get("total_tokens")), reported_input, reported_output)
    return _KnownCounts(
        _reported_or_derived(reported_input, total, reported_output),
        _reported_or_derived(reported_output, total, reported_input),
        total,
    )


def _reasoning_tokens(usage: Mapping[str, object]) -> int:
    details: Final = as_str_mapping(_token_details(usage).get("output_tokens_details"))
    reasoning: Final = None if details is None else _token_count(details.get("reasoning_tokens"))
    return reasoning or 0


def _split_total(total: int, estimated_input: int, estimated_output: int) -> Mapping[str, int]:
    estimated_total: Final = estimated_input + estimated_output
    input_tokens: Final = 0 if estimated_total == 0 else round(total * estimated_input / estimated_total)
    return {"input_tokens": input_tokens, "output_tokens": total - input_tokens, "total_tokens": total}


def _filled_counts(
    known: _KnownCounts, estimated: Callable[[], ResponseAPIUsage], reasoning_tokens: int
) -> Mapping[str, int]:
    if known.input_tokens is None and known.output_tokens is None and known.total_tokens is not None:
        return _split_total(known.total_tokens, estimated().input_tokens, estimated().output_tokens + reasoning_tokens)
    input_tokens: Final = estimated().input_tokens if known.input_tokens is None else known.input_tokens
    output_tokens: Final = (
        estimated().output_tokens + reasoning_tokens if known.output_tokens is None else known.output_tokens
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens if known.total_tokens is None else known.total_tokens,
    }


def _usage_or_error(usage: Mapping[str, object]) -> ResponseAPIUsage | ValidationError:
    try:
        return ResponseAPIUsage.model_validate(usage)
    except ValidationError as error:
        return error


def _without_path(fields: Mapping[str, object], path: tuple[int | str, ...]) -> Mapping[str, object]:
    match path:
        case (str() as key, str() as inner, *rest) if inner in (nested := as_str_mapping(fields.get(key)) or {}):
            return {**fields, key: _without_path(nested, (inner, *rest))}
        case _:
            return {name: value for name, value in fields.items() if (name,) != path[:1]}


def _usage_keeping_valid_fields(usage: Mapping[str, object], counts: Mapping[str, int]) -> ResponseAPIUsage:
    validated: Final = _usage_or_error(usage)
    if isinstance(validated, ResponseAPIUsage):
        return validated
    kept: Final = _usage_or_error(reduce(_without_path, (error["loc"] for error in validated.errors()), usage))
    return kept if isinstance(kept, ResponseAPIUsage) else ResponseAPIUsage.model_validate(counts)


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


def _is_object_sequence(value: object) -> TypeIs[Sequence[object]]:  # guard-ok: a list is a Sequence of anything
    return isinstance(value, list)


def _is_object_dict(
    value: object,
) -> TypeIs[dict[str, object]]:  # guard-ok: wire dicts have str keys  # mutable-ok: callers rewrite ids in place
    return isinstance(value, dict)


def normalize_responses_api_stream_options(
    stream_options: object,
) -> ResponsesAPIStreamOptions | None:
    if not isinstance(stream_options, Mapping):
        return None
    include_obfuscation: Final = stream_options.get("include_obfuscation")
    if not isinstance(include_obfuscation, bool):
        return None
    return ResponsesAPIStreamOptions(include_obfuscation=include_obfuscation)


def _provider_mapped_params(
    config: BaseResponsesAPIConfig,
    params: ResponsesAPIOptionalRequestParams,
    model: str,
    drop_params: bool,
    allowed_openai_params: Collection[str],
) -> Mapping[str, object]:
    from litellm.llms.openai_like.dynamic_config import MapsAllowedResponsesParams

    if isinstance(config, MapsAllowedResponsesParams):
        return config.map_openai_params_allowing(params, model, drop_params, allowed_openai_params)
    return config.map_openai_params(response_api_optional_params=params, model=model, drop_params=drop_params)


def _is_chat_text_part(part: object) -> bool:
    return isinstance(part, dict) and part.get("type") == "text"


def _as_input_text_part(part: object) -> object:
    if isinstance(part, dict) and part.get("type") == "text":
        return {**part, "type": "input_text"}
    return part


_RequestInputT: Final = TypeVar("_RequestInputT")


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
    def _check_valid_arg(
        supported_params: list[str] | None,
        non_default_params: dict,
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
    ) -> dict:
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
                model,
                should_drop_params,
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
        params: dict[str, Any],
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
        special_params: Final[dict[str, object]] = params.pop("kwargs", {})

        additional_drop_params: Final[list[str] | None] = params.pop("additional_drop_params", None)
        non_default_params: Final = _apply_nested_drop_params(
            PreProcessNonDefaultParams.base_pre_process_non_default_params(
                passed_params=params,
                special_params=special_params,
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
        litellm_metadata: Mapping[str, Any] | None = None,
    ) -> ResponsesAPIResponse | dict[str, object]:
        """Update the responses_api_response_id with model_id and custom_llm_provider.

        Handles both ``ResponsesAPIResponse`` objects and plain dictionaries returned
        by some streaming providers.
        """
        litellm_metadata = litellm_metadata or {}
        model_info: Final[dict[str, Any]] = litellm_metadata.get("model_info", {}) or {}
        model_id: Final = model_info.get("id")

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
    def _build_encrypted_item_id(model_id: str, item_id: str) -> str:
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
    def wrap_encrypted_content_with_model_id(encrypted_content: str, model_id: str) -> str:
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
        model_id: str | None,
    ) -> Union["ResponsesAPIResponse", dict[str, object]]:
        """Rewrite item IDs for output items that contain ``encrypted_content``.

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

        if not isinstance(output, list):
            return response

        for item in output:
            if isinstance(item, dict):
                item_id = item.get("id")
                encrypted_content = item.get("encrypted_content")

                if encrypted_content and isinstance(encrypted_content, str):
                    # Always wrap encrypted_content with model_id for redundancy
                    item["encrypted_content"] = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        encrypted_content, model_id
                    )
                    # Also encode the ID if present
                    if item_id and isinstance(item_id, str):
                        item["id"] = ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, item_id)
            else:
                item_id = getattr(item, "id", None)
                encrypted_content = getattr(item, "encrypted_content", None)

                if encrypted_content and isinstance(encrypted_content, str):
                    # Always wrap encrypted_content with model_id for redundancy
                    try:
                        item.encrypted_content = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                            encrypted_content, model_id
                        )
                    except AttributeError:
                        pass
                    # Also encode the ID if present
                    if item_id and isinstance(item_id, str):
                        try:
                            item.id = ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, item_id)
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
            ResponsesAPIRequestUtils._without_encrypted_reasoning(item)
            if should_strip is None or (isinstance(item, Mapping) and should_strip(cast(Mapping[str, object], item)))
            else item
            for item in items
        )
        items[:] = (item for item in stripped if item is not None)

    @staticmethod
    def _without_encrypted_reasoning(item: object) -> object | None:
        if not isinstance(item, dict):
            return item
        reasoning: Final = cast(Mapping[str, object], item)  # cast-ok: untyped client json
        if reasoning.get("type") != "reasoning" or not reasoning.get("encrypted_content"):
            return reasoning
        readable: Final = any(
            ResponsesAPIRequestUtils._has_readable_text(reasoning.get(key)) for key in ("summary", "content")
        )
        if not readable:
            return None
        kept: Final[dict[str, object]] = {  # mutable-ok: request item rebuilt without the undecryptable keys
            key: value for key, value in reasoning.items() if key not in ("encrypted_content", "id")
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
        model_id: str | None,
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
        model_id: str | None,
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
        model_id: str | None,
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
        model_id: str | None,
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
        model_id: str | None,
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
        responses_api_response: ResponsesAPIResponse | dict[str, Any],
        custom_llm_provider: str | None,
        litellm_metadata: Mapping[str, Any] | None = None,
    ) -> ResponsesAPIResponse | dict[str, object]:
        """Encode container IDs in the response output with provider/model info.

        This walks through all output items and encodes any container_id fields
        so that follow-up container API calls can auto-route to the correct provider.
        """
        litellm_metadata = litellm_metadata or {}
        model_info: Final[dict[str, Any]] = litellm_metadata.get("model_info", {}) or {}
        model_id: Final = model_info.get("id")

        # Get the output list
        if isinstance(responses_api_response, dict):
            output = responses_api_response.get("output", [])
        else:
            output = getattr(responses_api_response, "output", [])

        if not output:
            return responses_api_response

        for item in output:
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
    def extract_mcp_headers_from_request(
        secret_fields: dict[str, Any] | None,
        tools: Iterable[object] | None,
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

        from litellm.proxy._experimental.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        # Extract headers from secret_fields which contains the original request headers
        raw_headers_from_request: dict[str, str] | None = None
        if secret_fields and isinstance(secret_fields, dict):
            raw_headers_from_request = secret_fields.get("raw_headers")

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
    def usage_counts_need_estimate(usage: object) -> bool:
        fields: Final = as_str_mapping(usage)
        if fields is None or not ResponseAPILoggingUtils.is_response_api_usage(fields):
            return False
        return _known_counts(fields).need_estimate

    @staticmethod
    def usage_with_missing_counts_filled(
        usage: object, estimate: Callable[[], ResponseAPIUsage]
    ) -> ResponseAPIUsage | None:
        fields: Final = as_str_mapping(usage)
        if fields is None or not ResponseAPILoggingUtils.is_response_api_usage(fields):
            return None
        counts: Final = _filled_counts(_known_counts(fields), cache(estimate), _reasoning_tokens(fields))
        return _usage_keeping_valid_fields({**fields, **_token_details(fields), **counts}, counts)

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
        prompt_tokens_details: PromptTokensDetailsWrapper | None = None
        if response_api_usage.input_tokens_details:
            if isinstance(response_api_usage.input_tokens_details, dict):
                prompt_tokens_details = PromptTokensDetailsWrapper(**response_api_usage.input_tokens_details)
            else:
                prompt_tokens_details = PromptTokensDetailsWrapper(
                    cached_tokens=getattr(response_api_usage.input_tokens_details, "cached_tokens", None),
                    audio_tokens=getattr(response_api_usage.input_tokens_details, "audio_tokens", None),
                    text_tokens=getattr(response_api_usage.input_tokens_details, "text_tokens", None),
                    image_tokens=getattr(response_api_usage.input_tokens_details, "image_tokens", None),
                    cached_tokens_details=getattr(
                        response_api_usage.input_tokens_details, "cached_tokens_details", None
                    ),
                    video_tokens=getattr(response_api_usage.input_tokens_details, "video_tokens", None),
                    cache_write_tokens=getattr(response_api_usage.input_tokens_details, "cache_write_tokens", None),
                    web_search_requests=getattr(response_api_usage.input_tokens_details, "web_search_requests", None),
                    google_maps_grounding_requests=getattr(
                        response_api_usage.input_tokens_details, "google_maps_grounding_requests", None
                    ),
                )
        completion_tokens_details: CompletionTokensDetailsWrapper | None = None
        output_tokens_details: Final[OutputTokensDetails | None] = getattr(
            response_api_usage, "output_tokens_details", None
        )
        if output_tokens_details:
            reasoning_tokens: Final = _output_token_detail(output_tokens_details, "reasoning_tokens")
            image_tokens: Final = _output_token_detail(output_tokens_details, "image_tokens")
            audio_tokens: Final = _output_token_detail(output_tokens_details, "audio_tokens")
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
                    other_modality_tokens=(audio_tokens or 0) + (image_tokens or 0),
                ),
                audio_tokens=audio_tokens,
            )

        extra_usage_fields: Final = {
            key: value
            for key, value in (response_api_usage.model_extra or {}).items()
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
