"""
Utility functions for base LLM classes.
"""

import copy
import functools
import itertools
import json
import math
import re
import secrets
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Final, TypeAlias

import httpx
from openai.lib import _parsing, _pydantic  # pyright: ignore[reportPrivateUsage]  # SDK parser internals
from pydantic import BaseModel, JsonValue, PositiveFloat, TypeAdapter, ValidationError
from typing_extensions import TypeIs  # noqa: TID251  # narrows a message to its system member by the role literal

from litellm._logging import verbose_logger
from litellm.constants import ANTHROPIC_BILLING_METADATA_PREFIX, DEFAULT_MAX_RECURSE_DEPTH
from litellm.exceptions import MalformedRequestFieldError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionCachedContent,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionToolCallChunk,
    ChatCompletionUserMessage,
)
from litellm.types.utils import (
    CountContextManagement,
    Message,
    ProviderSpecificModelInfo,
    TokenCountMessagesFormat,
    TokenCountResponse,
)

_SECONDS: Final[TypeAdapter[float]] = TypeAdapter(PositiveFloat)


def deployment_timeout(litellm_params: Mapping[str, object]) -> float | httpx.Timeout | None:
    timeout: Final = litellm_params.get("timeout")
    if timeout is None or isinstance(timeout, httpx.Timeout):
        return timeout
    try:
        return _SECONDS.validate_python(timeout)
    except ValidationError:
        return None


def deployment_litellm_params(deployment: Mapping[str, object] | None) -> Mapping[str, object]:
    params: Final = None if deployment is None else as_str_mapping(deployment.get("litellm_params"))
    return MappingProxyType({}) if params is None else params


def optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


class BaseTokenCounter(ABC):
    includes_framing: ClassVar[bool] = True
    estimates_on_any_failure: ClassVar[bool] = False

    @abstractmethod
    async def count_tokens(
        self,
        model_to_use: str,
        messages: list[dict[str, Any]] | None,
        contents: list[dict[str, object]] | None,
        deployment: dict[str, object] | None = None,
        request_model: str = "",
        tools: list[dict[str, Any]] | None = None,
        system: Any | None = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        pass

    @abstractmethod
    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        """
        Returns True if we should the this API for token counting for the selected `custom_llm_provider`
        """
        return False

    def with_reasoning_effort(self, reasoning_effort: str) -> "BaseTokenCounter":
        return self


class BaseLLMModelInfo(ABC):
    def get_provider_info(
        self,
        model: str,
    ) -> ProviderSpecificModelInfo | None:
        """
        Default values all models of this provider support.
        """
        return None

    def get_model_cost_key(self, model: str) -> str | None:
        """
        Maps the model name a user sends to the key `litellm.model_cost` stores it under, when the two differ.
        `get_model_info` tries this key once the exact `model` and `provider/model` keys miss. The default None means
        the provider's user-facing names already match the cost map, so there is nothing extra to try.
        """
        return None

    def lists_served_model_ids(self) -> bool:
        return False

    @abstractmethod
    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        Returns a list of models supported by this provider.
        """
        return []

    def discover_models(
        self, litellm_params: Mapping[str, object] | None = None
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        """
        Live model discovery for a configured deployment. Defaults to the api_key/api_base
        facade every provider already implements via ``get_models``; a provider whose
        discovery needs more of ``litellm_params`` (e.g. Anthropic's workload identity
        federation) overrides this instead of widening ``get_models`` for every provider.
        """
        api_key: Final = litellm_params.get("api_key") if litellm_params is not None else None
        api_base: Final = litellm_params.get("api_base") if litellm_params is not None else None
        return self.get_models(
            api_key=api_key if isinstance(api_key, str) else None,
            api_base=api_base if isinstance(api_base, str) else None,
        )

    @staticmethod
    @abstractmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        pass

    @staticmethod
    @abstractmethod
    def get_api_base(
        api_base: str | None = None,
    ) -> str | None:
        pass

    @abstractmethod
    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        pass

    @staticmethod
    @abstractmethod
    def get_base_model(model: str) -> str | None:
        """
        Returns the base model name from the given model name.

        Some providers like bedrock - can receive model=`invoke/anthropic.claude-3-opus-20240229-v1:0` or `converse/anthropic.claude-3-opus-20240229-v1:0`
            This function will return `anthropic.claude-3-opus-20240229-v1:0`
        """

    def get_token_counter(self) -> BaseTokenCounter | None:
        """
        Factory method to create a token counter for this provider.

        Returns:
            Optional TokenCounterInterface implementation for this provider,
            or None if token counting is not supported.
        """
        return None


def convert_tool_response_to_message(
    tool_calls: list[ChatCompletionToolCallChunk],
) -> Message | None:
    """
    In JSON mode, Anthropic API returns JSON schema as a tool call, we need to convert it to a message to follow the OpenAI format

    """
    ## HANDLE JSON MODE - anthropic returns single function call
    json_mode_content_str: Final[str | None] = tool_calls[0]["function"].get("arguments")
    try:
        if json_mode_content_str is not None:
            args: Final = _DECODED_JSON.validate_python(json.loads(json_mode_content_str))
            args_object: Final = as_str_mapping(args)
            if args_object is not None and (values := args_object.get("values")) is not None:
                return Message(content=json.dumps(values))
            # a lot of the times the `values` key is not present in the tool response
            # relevant issue: https://github.com/BerriAI/litellm/issues/6741
            return Message(content=json.dumps(args))
    except json.JSONDecodeError:
        # json decode error does occur, return the original tool response str
        return Message(content=json_mode_content_str)
    return None


_convert_tool_response_to_message = convert_tool_response_to_message


def _json_types(value: object) -> frozenset[str]:
    match value:
        case bool():
            return frozenset({"boolean"})
        case int():
            return frozenset({"integer", "number"})
        case float():
            return frozenset({"integer", "number"}) if value.is_integer() else frozenset({"number"})
        case str():
            return frozenset({"string"})
        case None:
            return frozenset({"null"})
        case list():
            return frozenset({"array"})
        case _:
            return frozenset({"object"})


@dataclass(frozen=True, slots=True)
class ResponseFormatSchema:
    declared_names: frozenset[str]
    document: Mapping[str, JsonValue]
    required_names: frozenset[str] = frozenset()
    allows_undeclared_keys: bool = False

    @property
    def accepts_a_lone_undeclared_key(self) -> bool:
        return self.allows_undeclared_keys and not self.required_names

    def fits_as_the_whole_answer(self, value: Mapping[str, JsonValue]) -> bool:
        return _fits_schema(self.document, self.document, value, _OWN_KEYS_AND_THEIR_VALUE_TYPES, itertools.count())

    def properties_field_holds(self, value: Mapping[str, JsonValue]) -> bool:
        properties: Final = _schema_object(self.document.get("properties")) or {}
        return _fits_schema(
            self.document, properties.get("properties"), value, _PROPERTIES_FIELD_LEVELS, itertools.count()
        )


_DECODED_JSON: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, JsonValue])
_NAMES: Final = TypeAdapter(frozenset[str])


def as_json_object(value: object) -> Mapping[str, JsonValue] | None:
    try:
        return _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return None


@dataclass(frozen=True, slots=True)
class SourceNumber:
    text: str


_JsonScalar: TypeAlias = str | bool | int | float | None
AnswerValue: TypeAlias = SourceNumber | _JsonScalar | Sequence["AnswerValue"] | Mapping[str, "AnswerValue"]


def as_answer_object(value: AnswerValue) -> Mapping[str, AnswerValue] | None:
    return value if isinstance(value, Mapping) else None


def _source_float(text: str) -> float | SourceNumber:
    value: Final = float(text)
    written_as_zero: Final = not any(digit in "123456789" for digit in text.lower().partition("e")[0])
    return value if math.isfinite(value) and (value != 0 or written_as_zero) else SourceNumber(text)


def _source_int(text: str) -> int | SourceNumber:
    try:
        return int(text)
    except ValueError:
        return SourceNumber(text)


def _is_decoded_json_object(
    decoded: object,
) -> TypeIs[Mapping[str, AnswerValue]]:  # guard-ok: json.loads with the source-number hooks yields only answer values
    return isinstance(decoded, dict)


def decoded_answer_object(text: str) -> Mapping[str, AnswerValue] | None:
    try:
        decoded: Final = _DECODED_JSON.validate_python(
            json.loads(text, parse_float=_source_float, parse_int=_source_int)
        )
    except (json.JSONDecodeError, RecursionError):
        return None
    return decoded if _is_decoded_json_object(decoded) else None


def _marked_source_number(marker: str, number: SourceNumber) -> str:
    return marker + number.text


def answer_json_text(value: AnswerValue, *, ensure_ascii: bool) -> str:
    marker: Final = secrets.token_hex(16)
    encoded: Final = json.dumps(
        value, ensure_ascii=ensure_ascii, default=functools.partial(_marked_source_number, marker)
    )
    return re.sub(f'"{marker}([^"]*)"', r"\1", encoded)


def _names(value: object) -> frozenset[str]:
    try:
        return _NAMES.validate_python(value)
    except ValidationError:
        return frozenset()


def _allows_undeclared_keys(document: Mapping[str, JsonValue]) -> bool:
    additional_properties: Final = document.get("additionalProperties")
    return (
        additional_properties is True
        or as_json_object(additional_properties) is not None
        or bool(as_json_object(document.get("patternProperties")))
    )


def response_format_schema(value: object) -> ResponseFormatSchema | None:
    document: Final = as_json_object(value)
    if document is None:
        return None
    properties: Final = as_json_object(document.get("properties", {}))
    if properties is None:
        return None
    required_names: Final = _names(document.get("required", ()))
    return ResponseFormatSchema(
        declared_names=frozenset(properties) | required_names,
        required_names=required_names,
        allows_undeclared_keys=_allows_undeclared_keys(document),
        document=document,
    )


def _schema_object(value: JsonValue) -> Mapping[str, JsonValue] | None:
    return value if isinstance(value, Mapping) else None


def _local_definition(document: Mapping[str, JsonValue], reference: str) -> Mapping[str, JsonValue] | None:
    section, _, name = reference.removeprefix("#/").partition("/")
    definitions: Final = _schema_object(document.get(section)) if section in {"$defs", "definitions"} else None
    return None if definitions is None else _schema_object(definitions.get(name))


def _schema_types(schema: Mapping[str, JsonValue]) -> frozenset[str]:
    schema_type: Final = schema.get("type")
    return _names([schema_type] if isinstance(schema_type, str) else schema_type)


_OWN_KEYS_AND_THEIR_VALUE_TYPES: Final = 2
_PROPERTIES_FIELD_LEVELS: Final = 32
_SCHEMA_CHECK_STEPS: Final = 10_000
_ANY_SCHEMA: Final[Mapping[str, JsonValue]] = MappingProxyType({})


def _alternatives(schema: Mapping[str, JsonValue]) -> tuple[JsonValue, ...]:
    alternatives: Final = schema.get("anyOf", schema.get("oneOf"))
    return tuple(alternatives) if isinstance(alternatives, list) else ()


def _undeclared_entry_schema(
    schema: Mapping[str, JsonValue], declared: Mapping[str, JsonValue]
) -> Mapping[str, JsonValue] | None:
    additional_properties: Final = schema.get("additionalProperties")
    open_by_default: Final = additional_properties is None and not declared
    if additional_properties is True or open_by_default or _schema_object(schema.get("patternProperties")):
        return _ANY_SCHEMA
    return _schema_object(additional_properties)


def _entry_fits(
    document: Mapping[str, JsonValue],
    declared: Mapping[str, JsonValue],
    undeclared: Mapping[str, JsonValue] | None,
    entry: tuple[str, JsonValue],
    levels: int,
    steps: Iterator[int],
    depth: int,
) -> bool:
    key, value = entry
    if key in declared:
        return _fits_schema(document, declared[key], value, levels, steps, depth)
    return undeclared is not None and _fits_schema(document, undeclared, value, levels, steps, depth)


def _object_fits(
    document: Mapping[str, JsonValue],
    schema: Mapping[str, JsonValue],
    value: Mapping[str, JsonValue],
    levels: int,
    steps: Iterator[int],
    depth: int,
) -> bool:
    declared: Final = _schema_object(schema.get("properties")) or {}
    undeclared: Final = _undeclared_entry_schema(schema, declared)
    return _names(schema.get("required", ())).issubset(value) and all(
        _entry_fits(document, declared, undeclared, entry, levels, steps, depth) for entry in value.items()
    )


def _fits_schema(
    document: Mapping[str, JsonValue],
    schema: JsonValue | Mapping[str, JsonValue],
    value: JsonValue | Mapping[str, JsonValue],
    levels: int,
    steps: Iterator[int],
    depth: int = 0,
    seen_references: frozenset[str] = frozenset(),
) -> bool:
    if not isinstance(schema, Mapping) or depth >= DEFAULT_MAX_RECURSE_DEPTH or next(steps) >= _SCHEMA_CHECK_STEPS:
        return True
    reference: Final = schema.get("$ref")
    if isinstance(reference, str):
        return reference in seen_references or _fits_schema(
            document,
            _local_definition(document, reference),
            value,
            levels,
            steps,
            depth + 1,
            seen_references | {reference},
        )
    alternatives: Final = _alternatives(schema)
    if alternatives:
        return any(
            _fits_schema(document, branch, value, levels, steps, depth + 1, seen_references) for branch in alternatives
        )
    types: Final = _schema_types(schema)
    if types and types.isdisjoint(_json_types(value)):
        return False
    return (
        levels <= 1
        or not isinstance(value, Mapping)
        or _object_fits(document, schema, value, levels - 1, steps, depth + 1)
    )


RESPONSE_FORMAT_ENVELOPE_NAME_KEYS: Final = frozenset({"name", "tool_name"})


@dataclass(frozen=True, slots=True)
class _EnvelopeLayer:
    inner: Mapping[str, AnswerValue]
    names_the_tool: bool


def answer_object_or_encoded_object(value: AnswerValue) -> Mapping[str, AnswerValue] | None:
    return decoded_answer_object(value) if isinstance(value, str) else as_answer_object(value)


def _label_keys(payload_object: Mapping[str, AnswerValue], schema: ResponseFormatSchema) -> frozenset[str]:
    if not schema.required_names:
        return frozenset()
    return frozenset(
        key for key, value in payload_object.items() if isinstance(value, str) and key not in schema.declared_names
    )


def _envelope_layer(
    payload_object: Mapping[str, AnswerValue], schema: ResponseFormatSchema, tool_name: str
) -> _EnvelopeLayer | None:
    name_keys: Final = frozenset(
        key for key in RESPONSE_FORMAT_ENVELOPE_NAME_KEYS if payload_object.get(key) == tool_name
    )
    label_keys: Final = name_keys or _label_keys(payload_object, schema)
    wrapper_keys: Final = tuple(key for key in payload_object if key not in label_keys)
    if len(wrapper_keys) != 1 or wrapper_keys[0] in schema.declared_names:
        return None
    wrapped: Final = payload_object[wrapper_keys[0]]
    inner: Final = answer_object_or_encoded_object(wrapped) if name_keys else as_answer_object(wrapped)
    return None if inner is None else _EnvelopeLayer(inner=inner, names_the_tool=bool(name_keys))


def _envelope_layers(
    payload_object: Mapping[str, AnswerValue], schema: ResponseFormatSchema, tool_name: str
) -> Iterator[_EnvelopeLayer]:
    layer = _envelope_layer(payload_object, schema, tool_name)  # rebind-ok: the recursion gate needs a loop
    while layer is not None:
        yield layer
        layer = _envelope_layer(layer.inner, schema, tool_name)


def _schema_object_inside_envelope(
    payload_object: Mapping[str, AnswerValue], schema: ResponseFormatSchema, tool_name: str
) -> Mapping[str, AnswerValue] | None:
    walk: Final = _envelope_layers(payload_object, schema, tool_name)
    layers: Final = tuple(walk if schema.declared_names else itertools.islice(walk, 1))
    schema_object: Final = next((layer.inner for layer in layers if _shares_a_schema_key(layer.inner, schema)), None)
    if schema_object is not None:
        return schema_object
    return next((layer.inner for layer in layers if layer.names_the_tool), None)


def _shares_a_schema_key(candidate: Mapping[str, AnswerValue], schema: ResponseFormatSchema) -> bool:
    return not schema.accepts_a_lone_undeclared_key and not schema.declared_names.isdisjoint(candidate)


def response_format_envelope_contents(
    payload_object: Mapping[str, AnswerValue], schema: ResponseFormatSchema, tool_name: str
) -> AnswerValue:
    schema_object: Final = _schema_object_inside_envelope(payload_object, schema, tool_name)
    if schema_object is not None:
        return schema_object
    return None if "values" in schema.declared_names else payload_object.get("values")


_LONE_SURROGATE: Final = re.compile("[\ud800-\udfff]")


def response_format_answer_json(value: AnswerValue) -> str:
    text: Final = answer_json_text(value, ensure_ascii=False)
    return answer_json_text(value, ensure_ascii=True) if _LONE_SURROGATE.search(text) else text


def unwrap_response_format_envelope(
    payload_object: Mapping[str, AnswerValue], schema: ResponseFormatSchema, tool_name: str
) -> AnswerValue:
    contents: Final = response_format_envelope_contents(payload_object, schema, tool_name)
    return payload_object if contents is None else contents


def _field_names(
    blocks: tuple[Mapping[str, AnswerValue], ...], key: str, schema: ResponseFormatSchema
) -> tuple[str, ...] | None:
    values: Final = (block[key] for block in blocks)
    names: Final = tuple(value for value in values if isinstance(value, str) and value in schema.declared_names)
    return names if len(frozenset(names)) == len(blocks) else None


def _is_a_label_every_block_repeats(blocks: tuple[Mapping[str, AnswerValue], ...], key: str) -> bool:
    return isinstance(blocks[0][key], str) and all(block[key] == blocks[0][key] for block in blocks)


def _value_key(blocks: tuple[Mapping[str, AnswerValue], ...], keys: frozenset[str]) -> str | None:
    if len(keys) == 1:
        return next(iter(keys))
    varying: Final = tuple(key for key in keys if not _is_a_label_every_block_repeats(blocks, key))
    return varying[0] if len(varying) == 1 else None


def _split_answer_fields(
    blocks: tuple[Mapping[str, AnswerValue], ...], schema: ResponseFormatSchema
) -> Mapping[str, AnswerValue] | None:
    keys: Final = frozenset(blocks[0])
    if not keys.isdisjoint(schema.declared_names) or any(frozenset(block) != keys for block in blocks):
        return None
    named: Final = tuple((key, names) for key in keys if (names := _field_names(blocks, key, schema)) is not None)
    if len(named) != 1:
        return None
    ((name_key, field_names),) = named
    value_key: Final = _value_key(blocks, keys - {name_key})
    if value_key is None:
        return None
    return dict(zip(field_names, (block[value_key] for block in blocks), strict=True))


def _merged_partial_answers(
    blocks: tuple[Mapping[str, AnswerValue], ...], schema: ResponseFormatSchema
) -> Mapping[str, AnswerValue] | None:
    keys: Final = frozenset(itertools.chain.from_iterable(blocks))
    if not keys <= schema.declared_names or len(keys) != sum(len(block) for block in blocks):
        return None
    return dict(itertools.chain.from_iterable(block.items() for block in blocks))


def split_response_format_answer(
    encoded_blocks: Sequence[str], schema: ResponseFormatSchema
) -> Mapping[str, AnswerValue] | None:
    decoded: Final = tuple(decoded_answer_object(encoded) for encoded in encoded_blocks)
    blocks: Final = tuple(block for block in decoded if block is not None)
    if len(blocks) < 2 or len(blocks) != len(decoded):
        return None
    named_fields: Final = _split_answer_fields(blocks, schema)
    return named_fields if named_fields is not None else _merged_partial_answers(blocks, schema)


def partial_response_format_answer(
    encoded_block: str, schema: ResponseFormatSchema
) -> Mapping[str, AnswerValue] | None:
    block: Final = decoded_answer_object(encoded_block)
    return block if block is not None and frozenset(block) <= schema.declared_names else None


def names_a_response_format_property(encoded_block: str, schema: ResponseFormatSchema) -> bool:
    block: Final = decoded_answer_object(encoded_block)
    if block is None:
        return False
    return any(isinstance(value, str) and value in schema.declared_names for value in block.values())


def _dict_to_response_format_helper(response_format: dict, ref_template: str | None = None) -> dict[str, object]:
    if ref_template is not None and response_format.get("type") == "json_schema":
        # Deep copy to avoid modifying original
        modified_format: Final = copy.deepcopy(response_format)
        schema: Final = modified_format["json_schema"]["schema"]

        # Update all $ref values in the schema
        def update_refs(schema: object) -> None:
            stack: Final[list[tuple[object, list[object]]]] = [(schema, [])]
            visited: Final[set[int]] = set()

            while stack:
                obj, path = stack.pop()
                obj_id = id(obj)

                if obj_id in visited:
                    continue
                visited.add(obj_id)

                if isinstance(obj, dict):
                    if "$ref" in obj:
                        ref_path = obj["$ref"]
                        model_name = ref_path.split("/")[-1]
                        obj["$ref"] = ref_template.format(model=model_name)

                    for k, v in obj.items():
                        if isinstance(v, (dict, list)):
                            stack.append((v, path + [k]))

                elif isinstance(obj, list):
                    for i, item in enumerate(obj):
                        if isinstance(item, (dict, list)):
                            stack.append((item, path + [i]))

        update_refs(schema)
        return modified_format
    return response_format


def type_to_response_format_param(
    response_format: type[BaseModel] | dict | None,
    ref_template: str | None = None,
) -> dict | None:
    """
    Re-implementation of openai's 'type_to_response_format_param' function

    Used for converting pydantic object to api schema.
    """
    if response_format is None:
        return None

    if isinstance(response_format, dict):
        return _dict_to_response_format_helper(response_format, ref_template)

    # type checkers don't narrow the negation of a `TypeGuard` as it isn't
    # a safe default behaviour but we know that at this point the `response_format`
    # can only be a `type`
    if not _parsing._completions.is_basemodel_type(response_format):  # pyright: ignore[reportPrivateUsage]  # SDK parser internals
        raise TypeError(f"Unsupported response_format type - {response_format}")

    if ref_template is not None:
        schema = response_format.model_json_schema(ref_template=ref_template)
    else:
        schema = _pydantic.to_strict_json_schema(response_format)

    return {
        "type": "json_schema",
        "json_schema": {
            "schema": schema,
            "name": response_format.__name__,
            "strict": True,
        },
    }


@dataclass(frozen=True, slots=True)
class DeveloperMessageWithoutContent:
    index: int
    content_is_null: bool


def _developer_message_fields(message: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(message)
    return fields if fields is not None and fields.get("role") == "developer" else None


def find_developer_message_without_content(messages: Sequence[object]) -> DeveloperMessageWithoutContent | None:
    developer_messages: Final = ((index, _developer_message_fields(message)) for index, message in enumerate(messages))
    found: Final = next(
        (
            (index, fields)
            for index, fields in developer_messages
            if fields is not None and fields.get("content") is None
        ),
        None,
    )
    if found is None:
        return None
    index, fields = found
    return DeveloperMessageWithoutContent(index=index, content_is_null="content" in fields)


def developer_message_without_content_error(
    missing: DeveloperMessageWithoutContent, *, model: str, llm_provider: str | None
) -> MalformedRequestFieldError:
    param: Final = f"messages[{missing.index}].content"
    message: Final = (
        f"Invalid type for '{param}': expected one of a string or array of objects, but got null instead."
        if missing.content_is_null
        else f"Missing required parameter: '{param}'."
    )
    return MalformedRequestFieldError(
        message=message,
        model=model,
        llm_provider=llm_provider,
        body={"type": "invalid_request_error", "param": param},
    )


def map_developer_role_to_system_role(
    messages: Sequence[AllMessageValues], *, model: str, llm_provider: str | None
) -> list[AllMessageValues]:
    """
    Translate `developer` role to `system` role for non-OpenAI providers.
    """
    missing_content: Final = find_developer_message_without_content(messages)
    if missing_content is not None:
        raise developer_message_without_content_error(missing_content, model=model, llm_provider=llm_provider)
    new_messages: Final[list[AllMessageValues]] = []
    for m in messages:
        if m["role"] == "developer":
            verbose_logger.debug(
                "Translating developer role to system role for non-OpenAI providers."
            )  # ensure user knows what's happening with their input.
            new_messages.append({"role": "system", "content": m["content"]})
        else:
            new_messages.append(m)
    return new_messages


SystemMessageContent: TypeAlias = str | list[object]

_system_content_adapter: Final = TypeAdapter[SystemMessageContent | None](SystemMessageContent | None)


def _system_content(message: ChatCompletionSystemMessage) -> SystemMessageContent | None:
    if "content" not in message:
        return ""
    try:
        content: Final = _system_content_adapter.validate_python(message["content"])
    except ValidationError:
        return None
    return "" if content is None else content


def _message_cache_control(message: ChatCompletionSystemMessage) -> ChatCompletionCachedContent | None:
    if "cache_control" not in message:
        return None
    return message["cache_control"]


_SystemPart: TypeAlias = tuple[SystemMessageContent, ChatCompletionCachedContent | None]


def _with_message_cache_control(
    blocks: Sequence[object], cache_control: ChatCompletionCachedContent | None
) -> tuple[object, ...]:
    last: Final = as_str_mapping(blocks[-1]) if blocks else None
    if last is None or cache_control is None or "cache_control" in last:
        return tuple(blocks)
    return (*blocks[:-1], {**last, "cache_control": cache_control})


def _as_system_message(message: AllMessageValues) -> AllMessageValues:
    if message["role"] != "developer":
        return message
    content_only: Final[ChatCompletionSystemMessage] = {"role": "system", "content": message["content"]}
    named: Final[ChatCompletionSystemMessage] = (
        content_only if "name" not in message else {**content_only, "name": message["name"]}
    )
    if "cache_control" not in message:
        return named
    cached: Final[ChatCompletionSystemMessage] = {**named, "cache_control": message["cache_control"]}
    return cached


def _text_blocks(
    content: SystemMessageContent, cache_control: ChatCompletionCachedContent | None
) -> tuple[object, ...]:
    if not isinstance(content, str):
        return _with_message_cache_control(content, cache_control)
    if not content:
        return ()
    if cache_control:
        cached_block: Final[ChatCompletionTextObject] = {
            "type": "text",
            "text": content,
            "cache_control": cache_control,
        }
        return (cached_block,)
    text_block: Final[ChatCompletionTextObject] = {"type": "text", "text": content}
    return (text_block,)


def _lone_text_block_text(blocks: Sequence[object]) -> str | None:
    match blocks:
        case [{"type": "text", "text": str() as text} as block] if block == {"type": "text", "text": text}:
            return text
        case _:
            return None


def _plain_text(content: SystemMessageContent, cache_control: ChatCompletionCachedContent | None) -> str | None:
    if cache_control:
        return None
    text: Final = content if isinstance(content, str) else _lone_text_block_text(content)
    if text is None or text.startswith(ANTHROPIC_BILLING_METADATA_PREFIX):
        return None
    return text


def _is_system_message(
    message: AllMessageValues,
) -> TypeIs[ChatCompletionSystemMessage]:  # guard-ok: the role literal picks the TypedDict member
    return message["role"] == "system"


def _with_leading_separator(blocks: tuple[object, ...]) -> tuple[object, ...]:
    first: Final = as_str_mapping(blocks[0])
    text: Final = None if first is None else first.get("text")
    if first is None or not isinstance(text, str) or text.startswith(ANTHROPIC_BILLING_METADATA_PREFIX):
        return blocks
    return ({**first, "text": f"\n\n{text}"}, *blocks[1:])


def _merged_system_content(parts: Sequence[_SystemPart]) -> SystemMessageContent:
    texts: Final = tuple(itertools.starmap(_plain_text, parts))
    if all(text is not None for text in texts):
        return "\n\n".join(text for text in texts if text)
    block_runs: Final = tuple(blocks for blocks in itertools.starmap(_text_blocks, parts) if blocks)
    separated: Final = (*block_runs[:1], *map(_with_leading_separator, block_runs[1:]))
    return list(itertools.chain.from_iterable(separated))


def _merged_system_message(
    run: Sequence[ChatCompletionSystemMessage], parts: Sequence[_SystemPart]
) -> ChatCompletionSystemMessage:
    content: Final = _merged_system_content(parts)
    named: Final = next((message for message in reversed(run) if "name" in message), None)
    if named is None:
        merged: Final[ChatCompletionSystemMessage] = {"role": "system", "content": content}
        return merged
    with_name: Final[ChatCompletionSystemMessage] = {"role": "system", "content": content, "name": named["name"]}
    return with_name


def _merged_run(run: tuple[AllMessageValues, ...]) -> tuple[AllMessageValues, ...]:
    system_run: Final = tuple(message for message in run if _is_system_message(message))
    if len(system_run) < 2:
        return run
    contents: Final = tuple((_system_content(message), _message_cache_control(message)) for message in system_run)
    parts: Final = tuple((content, cache_control) for content, cache_control in contents if content is not None)
    if len(parts) != len(contents):
        return run
    return (_merged_system_message(system_run, parts),)


def _merged_system_runs(messages: Sequence[AllMessageValues]) -> Iterator[AllMessageValues]:
    runs: Final = (tuple(run) for _, run in itertools.groupby(messages, key=_is_system_message))
    return itertools.chain.from_iterable(map(_merged_run, runs))


_INSTRUCTION_ROLES: Final = frozenset(("system", "developer"))


def leading_instruction_block_length(roles: Sequence[str | None]) -> int:
    return next((index for index, role in enumerate(roles) if role not in _INSTRUCTION_ROLES), len(roles))


def _closing_instruction_block_start(roles: Sequence[str | None], leading_length: int) -> int:
    last_conversation_index: Final = next(
        (index for index in range(len(roles) - 1, leading_length - 1, -1) if roles[index] not in _INSTRUCTION_ROLES),
        None,
    )
    if last_conversation_index is None or roles[last_conversation_index] != "assistant":
        return len(roles)
    return last_conversation_index + 1


def hoisted_instruction_indices(roles: Sequence[str | None]) -> tuple[int, ...]:
    """
    Indices of the leading instruction block plus every developer item after it, except
    a developer block that closes the conversation right after an assistant turn, which
    stays in place so the request does not end on the assistant's turn. Items without a
    role (tool calls and their outputs) count as conversation.
    """
    leading_length: Final = leading_instruction_block_length(roles)
    closing_start: Final = _closing_instruction_block_start(roles, leading_length)
    moved: Final = tuple(index for index in range(leading_length, closing_start) if roles[index] == "developer")
    return (*range(leading_length), *moved)


def closing_instruction_indices(roles: Sequence[str | None]) -> frozenset[int]:
    closing_start: Final = _closing_instruction_block_start(roles, leading_instruction_block_length(roles))
    return frozenset(range(closing_start, len(roles)))


def _role_name(role: object) -> str | None:
    return role if isinstance(role, str) else None


def _message_roles(messages: Sequence[AllMessageValues]) -> tuple[str | None, ...]:
    return tuple(_role_name(message["role"]) for message in messages)


def _hoisted_message_order(messages: Sequence[AllMessageValues]) -> tuple[int, ...]:
    hoisted: Final = hoisted_instruction_indices(_message_roles(messages))
    hoisted_set: Final = frozenset(hoisted)
    return (*hoisted, *(index for index in range(len(messages)) if index not in hoisted_set))


def _developer_message_as_user(message: AllMessageValues) -> AllMessageValues:
    if message["role"] != "developer":
        return message
    copied: Final = copy.deepcopy(message)
    if "cache_control" not in copied:
        as_user: Final[ChatCompletionUserMessage] = {"role": "user", "content": copied["content"]}
        return as_user
    cached_as_user: Final[ChatCompletionUserMessage] = {
        "role": "user",
        "content": copied["content"],
        "cache_control": copied["cache_control"],
    }
    return cached_as_user


def merge_system_message_runs(messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
    """
    Translate `developer` role to `system` role in place and fold each run of
    consecutive system messages into one, for chat templates that render a single
    system message per run.
    """
    return tuple(_merged_system_runs(tuple(map(_as_system_message, messages))))


def hoist_developer_messages_into_leading_system_message(
    messages: Sequence[AllMessageValues],
) -> Sequence[AllMessageValues]:
    """
    Place instructions for an OpenAI-compatible model whose chat template allows a single
    system message and only at the start: developer messages after the first user turn move
    into the leading system block, a developer message that closes the conversation right
    after an assistant turn becomes a user turn so the request does not end on the
    assistant's turn, and each run of consecutive system messages folds into one.
    """
    order: Final = _hoisted_message_order(messages)
    closing: Final = closing_instruction_indices(_message_roles(messages))
    placed: Final = tuple(
        _developer_message_as_user(messages[index]) if index in closing else messages[index] for index in order
    )
    return merge_system_message_runs(placed)
