"""Reads the typed config objects a cost map row carries into the flat names `get_model_info` serves.

A row's own objects answer first, a written `null` included. A key a row's object leaves out falls to the row's flat
field, then to the config type's default, then to a matching `fallback_generalizations` rule. A flat field that
`register_model` wrote stays above the objects, so a deployment's override keeps winning. Prices are not read from
the objects: billing reads the flat price fields, which `scheduled_pricing` and custom pricing write.
"""

import logging
from collections.abc import Iterator, Mapping, Set
from dataclasses import dataclass, field
from functools import reduce
from itertools import chain
from types import MappingProxyType
from typing import Final, get_args

from pydantic import BaseModel, ValidationError

from litellm.cost.model_config.anthropic import AnthropicChatModelCostMapConfig
from litellm.cost.model_config.gemini import GeminiChatModelCostMapConfig, GeminiRealtimeModelCostMapConfig
from litellm.cost.model_config.openai import OpenAIChatModelCostMapConfig
from litellm.cost.provider_config.anthropic import AnthropicProviderCostMapConfig
from litellm.cost.provider_config.bedrock import BedrockProviderCostMapConfig
from litellm.cost.provider_config.fireworks_ai import FireworksAIProviderCostMapConfig
from litellm.cost.provider_config.gemini import GeminiProviderCostMapConfig
from litellm.cost.provider_config.openai import OpenAIProviderCostMapConfig
from litellm.cost.provider_config.vertex_ai import VertexAIProviderCostMapConfig
from litellm.litellm_core_utils.core_helpers import as_str_mapping

verbose_logger: Final = logging.getLogger("LiteLLM")


_NO_RENAMES: Final[Mapping[str, str]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class RowConfigType:
    """One config object a row may carry: its typed class and the flat names of the keys it spells differently."""

    config: type[BaseModel]
    renamed: Mapping[str, str] = field(default_factory=lambda: _NO_RENAMES)

    def flat_name(self, key: str) -> str:
        return self.renamed.get(key, key)


def _prefixed(prefix: str, *keys: str) -> Mapping[str, str]:
    return {key: f"{prefix}_{key}" for key in keys}


def _supports_prefixed(provider: str, *things: str) -> Mapping[str, str]:
    return {f"supports_{thing}": f"supports_{provider}_{thing}" for thing in things}


ROW_CONFIG_TYPES: Final[Mapping[str, RowConfigType]] = MappingProxyType(
    {
        "anthropic_chat_model_config": RowConfigType(
            AnthropicChatModelCostMapConfig, MappingProxyType(_prefixed("anthropic", "computer_use_tool_type"))
        ),
        "gemini_chat_model_config": RowConfigType(
            GeminiChatModelCostMapConfig,
            MappingProxyType(
                _prefixed(
                    "gemini",
                    "max_image_size",
                    "requires_thought_signature",
                    "supports_function_call_id",
                    "supports_integer_enums",
                    "supports_penalty_parameters",
                    "supports_response_json_schema",
                    "uses_thinking_level",
                )
            ),
        ),
        "gemini_realtime_model_config": RowConfigType(
            GeminiRealtimeModelCostMapConfig, MappingProxyType(_prefixed("gemini", "audio_only_live", "native_audio"))
        ),
        "openai_chat_model_config": RowConfigType(OpenAIChatModelCostMapConfig),
        "anthropic_provider_config": RowConfigType(
            AnthropicProviderCostMapConfig, MappingProxyType(_supports_prefixed("anthropic", "compaction"))
        ),
        "bedrock_provider_config": RowConfigType(
            BedrockProviderCostMapConfig,
            MappingProxyType(
                {
                    **_prefixed(
                        "bedrock",
                        "converse_reasoning_signer",
                        "converse_supports_strict_tools",
                        "invoke_takes_openai_chat_body",
                        "output_config_effort_ceiling",
                        "supports_converse_tool_max_items_above_10000",
                        "supports_converse_ultrafast_service_tier",
                        "supports_converse_unsigned_reasoning_replay",
                        "supports_tool_call_streaming",
                    ),
                    **_supports_prefixed(
                        "bedrock",
                        "chat_completions_minimal_reasoning_effort",
                        "converse_cache_point",
                        "converse_reasoning_effort_block",
                        "converse_tool_result_images",
                        "invoke_messages",
                        "invoke_prompt",
                        "native_structured_output_by_default",
                        "runtime_chat_completions_inline_reasoning",
                        "runtime_chat_completions_response_format",
                        "runtime_chat_completions_tools_with_reasoning",
                        "tool_cache_point",
                    ),
                    **_supports_prefixed("anthropic", "compaction"),
                }
            ),
        ),
        "fireworks_ai_provider_config": RowConfigType(FireworksAIProviderCostMapConfig),
        "gemini_provider_config": RowConfigType(
            GeminiProviderCostMapConfig, MappingProxyType(_prefixed("gemini", "uses_v1alpha_api"))
        ),
        "openai_provider_config": RowConfigType(OpenAIProviderCostMapConfig),
        "vertex_ai_provider_config": RowConfigType(
            VertexAIProviderCostMapConfig,
            MappingProxyType(_prefixed("vertex_ai", "audio_api", "supports_speaker_labels_with_custom_vocabulary")),
        ),
    }
)


_ANNOTATION_NESTING: Final = 4


def _with_type_arguments(annotations: tuple[object, ...], _level: int) -> tuple[object, ...]:
    return tuple(chain.from_iterable((annotation, *get_args(annotation)) for annotation in annotations))


def _holds_a_price(annotation: object) -> bool:
    return float in reduce(_with_type_arguments, range(_ANNOTATION_NESTING), (annotation,))


def price_keys(config: type[BaseModel]) -> frozenset[str]:
    """The keys of a config class that hold a price or a price multiplier."""
    return frozenset(key for key, declared in config.model_fields.items() if _holds_a_price(declared.annotation))


_PRICE_KEYS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {row_key: price_keys(config_type.config) for row_key, config_type in ROW_CONFIG_TYPES.items()}
)


@dataclass(frozen=True, slots=True)
class RowConfigValues:
    """What a row's config objects say about its flat fields, prices left out."""

    written: Mapping[str, object]
    defaults: Mapping[str, object]


_NO_CONFIG_VALUES: Final = RowConfigValues(written=MappingProxyType({}), defaults=MappingProxyType({}))


def read_row_configs(row: Mapping[str, object]) -> Mapping[str, BaseModel]:
    """The typed config objects a row carries, by row key. An object that does not parse is left out."""
    carried: Final = ((row_key, row[row_key]) for row_key in ROW_CONFIG_TYPES if row.get(row_key) is not None)
    read: Final = ((row_key, _read(row_key, written)) for row_key, written in carried)
    return {row_key: config for row_key, config in read if config is not None}


def _read(row_key: str, written: object) -> BaseModel | None:
    try:
        return ROW_CONFIG_TYPES[row_key].config.model_validate(written)
    except ValidationError as error:
        verbose_logger.debug("ignoring %s on a cost map row, reading its flat fields instead: %s", row_key, error)
        return None


def row_config_values(row: Mapping[str, object]) -> RowConfigValues:
    configs: Final = read_row_configs(row)
    if not configs:
        return _NO_CONFIG_VALUES
    fields: Final = tuple(chain.from_iterable(_flat_fields(row_key, config) for row_key, config in configs.items()))
    return RowConfigValues(
        written={name: value for name, was_written, value in fields if was_written},
        defaults={name: value for name, was_written, value in fields if not was_written and value is not None},
    )


def _flat_fields(row_key: str, config: BaseModel) -> Iterator[tuple[str, bool, object]]:
    config_type: Final = ROW_CONFIG_TYPES[row_key]
    read: Final[Mapping[str, object]] = dict(config)
    as_json: Final[Mapping[str, object]] = config.model_dump(mode="json")
    return (
        (config_type.flat_name(key), key in config.model_fields_set, _as_written(value, as_json[key]))
        for key, value in read.items()
        if key not in _PRICE_KEYS[row_key]
    )


def _as_written(value: object, as_json: object) -> object:
    return value.model_dump(mode="json", exclude_none=True) if isinstance(value, BaseModel) else as_json


def with_row_configs(
    row: Mapping[str, object], *, registered: Set[str] = frozenset(), rule_filled: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    """A row's flat fields as `get_model_info` reads them, with its config objects, their defaults and the rules applied."""
    values: Final = row_config_values(row)
    written: Final = {name: value for name, value in values.written.items() if name not in registered}
    left_unset: Final = {name for name, value in written.items() if value is None and name not in row}
    read: Final = {**(rule_filled or {}), **values.defaults, **row, **written}
    return {name: value for name, value in read.items() if name not in left_unset}


def without_registered_config_keys(row: Mapping[str, object], registered: Set[str]) -> Mapping[str, object]:
    """The row for a reader that puts config objects above every flat field: a key `register_model` wrote flat leaves its object."""
    carried: Final = {
        row_key: written
        for row_key in ROW_CONFIG_TYPES
        if registered and (written := as_str_mapping(row.get(row_key))) is not None
    }
    kept: Final = {
        row_key: {
            key: value for key, value in written.items() if ROW_CONFIG_TYPES[row_key].flat_name(key) not in registered
        }
        for row_key, written in carried.items()
    }
    return {**row, **kept}
