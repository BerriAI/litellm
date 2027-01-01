from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from functools import lru_cache, partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Protocol, TypeAlias, cast, get_type_hints

import httpx
from openai.types.responses import ResponseReasoningItem
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.anthropic_cache_control_hook import (
    AnthropicCacheControlHook,
    deployment_model_info,
    deployment_prompt_cache_breakpoint_support,
    targets_openai_api,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    length_of,
    normalize_drop_params,
    process_response_headers,
    subscript,
    sum_of,
)
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    safe_convert_created_field,
)
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    drop_non_python_regex_patterns,
    flatten_combinators_and_drop_non_python_regex_patterns,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    cache_control_as_prompt_cache_breakpoint,
    default_ttl_prompt_cache_breakpoint_for,
    prompt_cache_breakpoint_for_wire,
    responses_prompt_cache_breakpoint_for,
    whole_prompt_cache_breakpoint_or_none,
    with_prompt_cache_breakpoint,
)
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.azure_ai.common_utils import is_azure_openai_host
from litellm.llms.base_llm.chat.transformation import BaseLLMException, RelayOnlyBodyLLMException
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.openai.chat.gpt_reasoning_transformation import (
    is_gpt_reasoning_series_name,
    is_openai_chat_latest_model,
    refused_reasoning_effort_warning,
    unsupported_reasoning_effort_message,
)
from litellm.llms.openai.responses.instruction_items import (
    SystemItemPlacement,
    has_instruction_items,
    system_first_input_and_params,
)
from litellm.llms.vertex_ai.gemini.web_search_calls import is_gemini_web_search_call
from litellm.responses.litellm_completion_transformation.custom_tools import TOOL_CALL_ITEM_ID_PREFIX_BY_TYPE
from litellm.responses.litellm_completion_transformation.reasoning_items import is_litellm_minted_reasoning_item
from litellm.responses.litellm_completion_transformation.tool_search import (
    input_without_unanswered_anthropic_tool_search_calls,
    is_anthropic_tool_search_chat_tool,
    is_openai_tool_search_tool,
    tools_with_anthropic_tool_search_mapped,
    tools_without_anthropic_tool_search,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import *
from litellm.types.responses.main import *
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.types.workload_identity import OPENAI_WIF_KWARGS_KEYS
from litellm.utils import declares_system_first

from ..common_utils import OpenAIError, is_openai_backed_api_base, without_cache_control
from ..workload_identity import get_workload_identity_bearer_token, resolve_openai_workload_identity_config

OPENAI_RESPONSES_API_MIN_MAX_OUTPUT_TOKENS: Final = 16
DROP_UNSUPPORTED_REASONING_WARNING: Final = (
    "Dropping reasoning=%r for model=%r (drop_params=True) because its model cost map entry lacks supports_reasoning."
)
_RAW_RESPONSE_JSON: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True))

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_ERROR_BODY: Final = TypeAdapter(dict[str, object])


def _decoded_error_body(
    error_message: str,
) -> dict[str, object] | None:  # mutable-ok: BaseLLMException.body is a dict
    try:
        return _ERROR_BODY.validate_json(error_message)
    except ValidationError:
        return None


def _nested_error_object(
    decoded: Mapping[str, object] | None,
) -> dict[str, object] | None:  # mutable-ok: BaseLLMException.body is a dict
    nested: Final = decoded.get("error") if decoded is not None else None
    return _ERROR_BODY.validate_python(nested) if isinstance(nested, dict) else None


_NO_TOOL_UPDATE: Final[Mapping[str, object]] = MappingProxyType({})
_MODEL_FAMILIES_REJECTING_TOP_LEVEL_SCHEMA_COMBINATORS: Final = ("gpt-4", "gpt-3.5", "chatgpt-4o", "o1", "o3", "o4")
_PROVIDERS_WITH_OPENAI_SCHEMA_VALIDATOR: Final = frozenset({LlmProviders.AZURE, LlmProviders.OPENAI})
_PROVIDERS_VALIDATING_TOOL_CALL_ITEM_IDS: Final = frozenset({LlmProviders.AZURE, LlmProviders.OPENAI})
_PROVIDERS_REPLAYING_ONLY_THEIR_OWN_REASONING: Final = frozenset(
    {LlmProviders.AZURE, LlmProviders.BEDROCK, LlmProviders.BEDROCK_MANTLE, LlmProviders.OPENAI}
)
_ROLES_READING_PROMPT_CACHE_BREAKPOINTS: Final = frozenset({"system", "developer", "user"})
_PART_TYPES_READING_PROMPT_CACHE_BREAKPOINTS: Final = frozenset({"input_text", "input_image", "input_file"})
_INPUT_PART_LIST_KEYS: Final = frozenset({"content", "output"})
_COMPACT_TRACKING_PARAMS: Final = frozenset({"metadata", "user"})
_COMPACT_REJECTED_PARAMS: Final = frozenset(
    {
        "background",
        "background_options",
        "context_management",
        "max_output_tokens",
        "max_tool_calls",
        "moderation",
        "partial_images",
        "prompt",
        "safety_identifier",
        "storage_routing",
        "store",
        "stream_options",
        "temperature",
        "tool_choice",
        "top_logprobs",
        "top_p",
        "truncation",
    }
)
_PROVIDERS_WITH_STRICT_COMPACT_PARAMS: Final = frozenset(
    {LlmProviders.OPENAI, LlmProviders.AZURE, LlmProviders.AZURE_AI}
)
_INPUT_ITEM: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_CONTENT_PARTS: Final[TypeAdapter[Sequence[Mapping[str, object]]]] = TypeAdapter(Sequence[Mapping[str, object]])


class _DeploymentHost(BaseModel):
    """`responses()` builds the params from raw kwargs, where callers may spell the host `base_url`."""

    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    api_base: object = None
    base_url: object = None


class _DropParamsSetting(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    drop_params: object = None


def drops_params(litellm_params: GenericLiteLLMParams) -> bool:
    setting: Final = _DropParamsSetting.model_validate(litellm_params)
    return litellm.drop_params is True or normalize_drop_params(setting.drop_params) is True


class _ToolDeferral(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    type: str = ""
    defer_loading: object = None
    tools: tuple[Mapping[str, object], ...] = ()

    @property
    def is_namespace(self) -> bool:
        return self.type == "namespace"

    @property
    def defers(self) -> bool:
        members_defer: Final = self.is_namespace and any(member.get("defer_loading") is True for member in self.tools)
        return self.defer_loading is True or members_defer


def _defer_loading_removed(fields: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in fields.items() if key != "defer_loading"}


def _tool_deferral(tool: object) -> _ToolDeferral:
    try:
        return _ToolDeferral.model_validate(tool)
    except ValidationError:
        return _ToolDeferral()


def _runs_tool_search(model: str, tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS]) -> bool:
    return any(_tool_deferral(tool).defers for tool in tools) and litellm.supports_tool_search(
        model=model, custom_llm_provider=LlmProviders.OPENAI.value
    )


def _without_defer_loading(tool: ALL_RESPONSES_API_TOOL_PARAMS) -> ALL_RESPONSES_API_TOOL_PARAMS:
    deferral: Final = _tool_deferral(tool)
    if not deferral.defers:
        return tool
    undeferred: Final = _defer_loading_removed(tool)
    members: Final = (
        {"tools": [_defer_loading_removed(member) for member in deferral.tools]} if deferral.is_namespace else {}
    )
    return cast(  # cast-ok: a TypedDict minus its deferral keys has no typed construction, and nothing else changes
        ALL_RESPONSES_API_TOOL_PARAMS, {**undeferred, **members}
    )


def _provider_name(provider: LlmProviders | str) -> str:
    """Configs generated from a provider JSON file return the slug as a plain str."""
    return provider.value if isinstance(provider, LlmProviders) else provider


_BreakpointFor: TypeAlias = Callable[[object], PromptCacheBreakpoint]


def _item_with_prompt_cache_breakpoints(item: object, breakpoint_for: _BreakpointFor) -> object:
    """Marks on assistant output and on tools are left for the strip that follows: OpenAI writes no cache there."""
    try:
        fields: Final = _INPUT_ITEM.validate_python(item)
    except ValidationError:
        return item
    if fields.get("type") == "function_call_output":
        return _with_prompt_cache_breakpoints_under(fields, "output", breakpoint_for)
    if fields.get("type", "message") == "message" and fields.get("role") in _ROLES_READING_PROMPT_CACHE_BREAKPOINTS:
        return _with_prompt_cache_breakpoints_under(fields, "content", breakpoint_for)
    return item


def _with_prompt_cache_breakpoints_under(
    item: Mapping[str, object], key: str, breakpoint_for: _BreakpointFor
) -> Mapping[str, object]:
    value: Final = item.get(key)
    item_mark: Final = item.get("cache_control")
    unmarked_item: Final = {name: field for name, field in item.items() if name != "cache_control"}
    if isinstance(value, str):
        if item_mark is None:
            return item
        text_part: Final[Mapping[str, object]] = {"type": "input_text", "text": value}
        return {
            **unmarked_item,
            key: [with_prompt_cache_breakpoint(text_part, breakpoint_for(item_mark))],
        }
    try:
        parts: Final = _CONTENT_PARTS.validate_python(value)
    except ValidationError:
        return item
    swapped_parts: Final = tuple(_part_with_prompt_cache_breakpoint(part, breakpoint_for) for part in parts)
    return {**unmarked_item, key: list(_with_breakpoint_on_last_reading_part(swapped_parts, item_mark, breakpoint_for))}


def _part_with_prompt_cache_breakpoint(
    part: Mapping[str, object], breakpoint_for: _BreakpointFor
) -> Mapping[str, object]:
    if part.get("type") not in _PART_TYPES_READING_PROMPT_CACHE_BREAKPOINTS:
        return part
    return cache_control_as_prompt_cache_breakpoint(part, breakpoint_for)


def _with_breakpoint_on_last_reading_part(
    parts: Sequence[Mapping[str, object]], item_mark: object, breakpoint_for: _BreakpointFor
) -> Sequence[Mapping[str, object]]:
    if item_mark is None:
        return parts
    reading_indexes: Final = [
        index for index, part in enumerate(parts) if part.get("type") in _PART_TYPES_READING_PROMPT_CACHE_BREAKPOINTS
    ]
    if not reading_indexes:
        return parts
    last: Final = reading_indexes[-1]
    marked_last: Final = with_prompt_cache_breakpoint(parts[last], breakpoint_for(item_mark))
    return (*parts[:last], marked_last, *parts[last + 1 :])


def _json_object_or_none(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None


def _json_array_or_empty(value: object) -> Sequence[object]:
    return value if isinstance(value, (list, tuple)) else ()


def _item_with_wire_safe_prompt_cache_breakpoints(item: object, to_wire: Callable[[object], object] | None) -> object:
    fields: Final = _json_object_or_none(item)
    if fields is None or not _carries_prompt_cache_breakpoint(fields):
        return item
    wire_safe_fields: Final = {
        key: _parts_with_wire_safe_prompt_cache_breakpoints(key, value, to_wire)
        for key, value in fields.items()
        if key != "prompt_cache_breakpoint"
    }
    unchanged: Final = "prompt_cache_breakpoint" not in fields and _same_objects(
        wire_safe_fields.values(), fields.values()
    )
    return item if unchanged else wire_safe_fields


def _same_objects(rebuilt: Iterable[object], originals: Iterable[object]) -> bool:
    return all(new is old for new, old in zip(rebuilt, originals, strict=True))


def _carries_prompt_cache_breakpoint(fields: Mapping[str, object]) -> bool:
    return "prompt_cache_breakpoint" in fields or any(
        _parts_carry_prompt_cache_breakpoint(fields.get(key)) for key in _INPUT_PART_LIST_KEYS
    )


def _parts_carry_prompt_cache_breakpoint(parts: object) -> bool:
    return any(isinstance(part, Mapping) and "prompt_cache_breakpoint" in part for part in _json_array_or_empty(parts))


def _parts_with_wire_safe_prompt_cache_breakpoints(
    key: str, value: object, to_wire: Callable[[object], object] | None
) -> object:
    if key not in _INPUT_PART_LIST_KEYS or not _parts_carry_prompt_cache_breakpoint(value):
        return value
    parts: Final = _json_array_or_empty(value)
    wire_safe_parts: Final = tuple(_part_with_wire_safe_prompt_cache_breakpoint(part, to_wire) for part in parts)
    return value if _same_objects(wire_safe_parts, parts) else list(wire_safe_parts)


def _part_with_wire_safe_prompt_cache_breakpoint(part: object, to_wire: Callable[[object], object] | None) -> object:
    fields: Final = _json_object_or_none(part)
    if fields is None or "prompt_cache_breakpoint" not in fields:
        return part
    marker: Final = fields["prompt_cache_breakpoint"]
    wire_marker: Final = None if to_wire is None else to_wire(marker)
    if to_wire is not None and wire_marker == marker:
        return part
    unmarked: Final = {key: value for key, value in fields.items() if key != "prompt_cache_breakpoint"}
    return with_prompt_cache_breakpoint(unmarked, wire_marker)


class _ReasoningSupportEntry(LiteLLMBaseModel):
    litellm_provider: str | None = None
    supports_reasoning: bool | None = None


_BUNDLED_COST_MAP: Final = TypeAdapter(dict[str, _ReasoningSupportEntry])


@lru_cache(maxsize=1)
def _bundled_openai_reasoning_models() -> frozenset[str]:
    """OpenAI models the cost map shipped with this release flags as reasoning models.

    The live map can lag this release (a pinned mirror, or a proxy on newer code than the
    map it fetches), and a lagging entry must never strip `reasoning` from a model this
    release knows accepts it.
    """
    bundled: Final = _BUNDLED_COST_MAP.validate_json(GetModelCostMap.read_local_model_cost_map_text())
    return frozenset(
        name
        for name, entry in bundled.items()
        if entry.litellm_provider == LlmProviders.OPENAI.value and entry.supports_reasoning is True
    )


class _DeleteResponseBody(TypedDict):
    """Decoded body of the Responses API delete call."""

    id: ReadOnly[str | None]
    object: ReadOnly[str | None]
    deleted: ReadOnly[bool | None]


class _DeleteResponse(Protocol):
    """The delete call's HTTP response, read for the decoded body it carries."""

    def json(self) -> _DeleteResponseBody: ...


class _JsonObjectResponse(Protocol):
    """A Responses API HTTP response, read for the JSON object it decodes to."""

    def json(self) -> dict[str, object]: ...


def _delete_response_body(response: _DeleteResponse) -> _DeleteResponseBody:
    """Decode a delete response body into the id, object and deleted fields it carries."""
    return response.json()


def _json_object_body(response: _JsonObjectResponse) -> dict[str, object]:
    """Decode a Responses API response body into its JSON object form."""
    return response.json()


def _reasoning_summary(reasoning_content: object) -> object:
    if length_of(reasoning_content) > 100:
        return sum_of(subscript(reasoning_content, slice(100)), "...")
    return reasoning_content


def list_input_items_query_params(
    after: str | None, before: str | None, include: Sequence[str] | None, limit: int, order: Literal["asc", "desc"]
) -> dict[str, object]:
    optional: Final = (("after", after), ("before", before), ("include[]", list(include) if include else None))
    return {
        **{key: value for key, value in optional if value is not None},
        "limit": limit,
        "order": order,
    }


class OpenAIResponsesAPIConfig(BaseResponsesAPIConfig):
    error_exception_class: ClassVar[type[BaseLLMException]] = BaseLLMException

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.OPENAI

    def supports_native_file_search(self) -> bool:
        return True

    def supports_encrypted_agent_messages(self) -> bool:
        return self.custom_llm_provider in (LlmProviders.OPENAI, LlmProviders.AZURE)

    @staticmethod
    def _is_gpt_5_model(model: str) -> bool:
        """Return True only for actual OpenAI GPT-5 models.

        Excludes pass-through models from other providers that happen to
        reference gpt-5 in their name (e.g. perplexity/openai/gpt-5.2).
        """
        parts: Final = model.split("/")
        if len(parts) > 1 and parts[0] not in ("openai",):
            return False
        return is_gpt_reasoning_series_name(model)

    @staticmethod
    def _model_map_lookup_name(model: str) -> str:
        return model

    @staticmethod
    def _supports_reasoning_effort_none(model: str) -> bool:
        """Return True if the model supports reasoning.effort='none'."""
        from litellm.utils import supports_none_reasoning_effort

        return supports_none_reasoning_effort(model=model, custom_llm_provider=None)

    @staticmethod
    def _effort_level_is_disabled(model: str, level: str) -> bool:
        """Whether the model's cost-map row turns this effort level off.

        The same row the chat gate reads, so a level the row refuses is refused on both wires
        and a new model needs its row, not code. This surface stays opt-out for every level,
        xhigh included, since it never refused a level the row omits; max is the exception, a
        level no flag can gate because the same model takes it here and refuses it on chat, so only
        a row that lists its reasoning_effort_levels refuses it.
        Azure overrides this so a bare deployment name reads the azure/ entry.
        """
        from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config

        return OpenAIGPT5Config.row_disables_reasoning_effort_level(model, level)

    @staticmethod
    def _effort_resolves_to_none(model: str, effort: str | None) -> bool:
        """Whether this request's reasoning effort ends up as "none", the one condition
        under which a non-default temperature is accepted.

        Delegates to the chat-completions gpt-5 config so both surfaces answer from one
        rule: the Responses API reaches the same models over a different wire, and a second
        copy of the rule here is what let this surface keep forwarding temperature after the
        chat surface stopped.
        """
        from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config

        return OpenAIGPT5Config.effort_resolves_to_none(model, effort)

    @staticmethod
    def supports_reasoning_param(model: str) -> bool:
        from litellm.utils import catalog_with_runtime_registrations, get_model_info_helper

        try:
            info: Final = get_model_info_helper(
                model=model.split("/")[-1], custom_llm_provider=LlmProviders.OPENAI.value
            )
        except Exception:
            return True
        declared: Final = info.get("supports_reasoning")
        if declared is not None:
            return declared
        if info["key"] in _bundled_openai_reasoning_models():
            return True
        # A Router writes a cost map row for every deployment, so an unlisted custom model resolves here with a
        # row that says nothing about reasoning. Only a row the catalog or register_model wrote means the model
        # is known not to reason. A row from the Router alone is still an unknown model, so it is not refused.
        return info["key"] not in catalog_with_runtime_registrations()

    @staticmethod
    def _is_known_non_reasoning_model(model: str) -> bool:
        from litellm.utils import is_known_non_reasoning_model

        return is_known_non_reasoning_model(model.split("/")[-1], LlmProviders.OPENAI.value)

    @staticmethod
    def _requests_reasoning_effort(reasoning: object) -> bool:
        return OpenAIResponsesAPIConfig._requested_effort(reasoning) is not None

    @staticmethod
    def _requested_effort(reasoning: object) -> object:
        mapping: Final = _json_object_or_none(reasoning)
        return mapping.get("effort") if mapping is not None else getattr(reasoning, "effort", None)

    @staticmethod
    def _enforce_min_max_output_tokens(max_output_tokens: "int | None") -> "int | None":
        """Raise sub-minimum max_output_tokens up to the OpenAI Responses API minimum.

        OpenAI's Responses API rejects max_output_tokens below 16 for every model
        (not gpt-5 specific), so a client like Claude Code that sends a max_tokens=1
        warmup probe on model switch would otherwise 400. Values that are None,
        already at/above the minimum, or not positive are returned unchanged.
        """
        if isinstance(max_output_tokens, int) and 0 < max_output_tokens < OPENAI_RESPONSES_API_MIN_MAX_OUTPUT_TOKENS:
            return OPENAI_RESPONSES_API_MIN_MAX_OUTPUT_TOKENS
        return max_output_tokens

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        All OpenAI Responses API params are supported
        """
        supported_params: Final = get_type_hints(ResponsesAPIRequestParams).keys()
        return list(
            set(
                [
                    "input",
                    "model",
                    "extra_headers",
                    "extra_query",
                    "extra_body",
                    "timeout",
                    "access_programs",
                ]
                + list(supported_params)
            )
        )

    def map_openai_params(
        self,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return dict(
            self.map_openai_params_for_deployment(
                response_api_optional_params, model, drop_params, declared_reasoning_efforts=None
            )
        )

    def honors_declared_reasoning_efforts(self) -> bool:
        return type(self).map_openai_params is OpenAIResponsesAPIConfig.map_openai_params

    def map_openai_params_for_deployment(
        self,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        model: str,
        drop_params: bool,
        *,
        declared_reasoning_efforts: Collection[str] | None,
    ) -> Mapping[str, object]:
        """No mapping applied since inputs are in OpenAI spec already.

        GPT-5 models have restrictions on temperature and top_p (only temperature=1
        is accepted, and top_p is rejected, unless reasoning.effort resolves to
        'none' on models that support it).
        Apply the same validation used by the chat completions path.
        """
        drops_o_series_temperature: Final = (
            self.custom_llm_provider == LlmProviders.OPENAI
            and (drop_params or litellm.drop_params)
            and "temperature" in response_api_optional_params
            and response_api_optional_params["temperature"] not in (None, 1)
            and litellm.openaiOSeriesConfig.is_model_o_series_model(model=model)
        )
        params: Final = {
            key: value
            for key, value in response_api_optional_params.items()
            if key != "temperature" or not drops_o_series_temperature
        }

        if "max_output_tokens" in params:
            params["max_output_tokens"] = self._enforce_min_max_output_tokens(params.get("max_output_tokens"))

        if (
            self.custom_llm_provider == LlmProviders.OPENAI
            and self._requests_reasoning_effort(params.get("reasoning"))
            and not self.supports_reasoning_param(model=model)
        ):
            if drop_params or litellm.drop_params:
                dropped_reasoning: Final = params.pop("reasoning", None)
                if self._requested_effort(dropped_reasoning) != "none" or not self._is_known_non_reasoning_model(model):
                    verbose_logger.warning(DROP_UNSUPPORTED_REASONING_WARNING, dropped_reasoning, model)
            else:
                raise litellm.UnsupportedParamsError(
                    message=(
                        f"{model} doesn't support `reasoning.effort` "
                        "(its model cost map entry lacks `supports_reasoning`). "
                        "To drop unsupported params set `litellm.drop_params = True`"
                    ),
                    status_code=400,
                )

        lookup_name: Final = self._model_map_lookup_name(model)
        if self._is_gpt_5_model(model=lookup_name) or (
            self.custom_llm_provider == LlmProviders.OPENAI and is_openai_chat_latest_model(lookup_name)
        ):
            reasoning: Final = params.get("reasoning") or {}
            requested_effort: Final = reasoning.get("effort") if isinstance(reasoning, dict) else None
            if (
                isinstance(reasoning, dict)
                and isinstance(requested_effort, str)
                and requested_effort not in (declared_reasoning_efforts or ())
                and self._effort_level_is_disabled(lookup_name, requested_effort)
            ):
                if not (drop_params or litellm.drop_params):
                    raise litellm.UnsupportedParamsError(
                        message=unsupported_reasoning_effort_message("reasoning.effort", requested_effort, model),
                        status_code=400,
                    )
                verbose_logger.warning(
                    refused_reasoning_effort_warning(
                        suggest_declared_levels=declared_reasoning_efforts is not None, suggest_base_model=False
                    ),
                    "reasoning.effort",
                    requested_effort,
                    model,
                    lookup_name,
                )
                remaining: Final = reasoning.copy()
                remaining.pop("effort", None)
                if remaining:
                    params["reasoning"] = remaining
                else:
                    params.pop("reasoning", None)
            forwarded_reasoning: Final = params.get("reasoning")
            effort: Final = forwarded_reasoning.get("effort") if isinstance(forwarded_reasoning, dict) else None
            supports_none: Final = self._supports_reasoning_effort_none(model=lookup_name)
            effort_is_none: Final = supports_none and self._effort_resolves_to_none(lookup_name, effort)

            temperature: Final = params.get("temperature")
            if temperature is not None and temperature != 1:
                if effort_is_none:
                    pass  # flexible temperature allowed
                elif drop_params or litellm.drop_params:
                    params.pop("temperature", None)
                else:
                    raise litellm.UnsupportedParamsError(
                        message=(
                            f"{model} doesn't support temperature={temperature} while reasoning is "
                            "active. Only temperature=1 is supported unless reasoning.effort resolves "
                            "to 'none', either set explicitly on the request or declared as the "
                            "model's default_reasoning_effort. "
                            "To drop unsupported params set `litellm.drop_params = True`"
                        ),
                        status_code=400,
                    )

            if "top_p" in params and not effort_is_none:
                if drop_params or litellm.drop_params:
                    params.pop("top_p", None)
                else:
                    raise litellm.UnsupportedParamsError(
                        message=(
                            f"{model} only supports top_p when reasoning.effort resolves to 'none', "
                            "either set explicitly on the request or declared as the model's "
                            "default_reasoning_effort. "
                            "To drop unsupported params set `litellm.drop_params = True`"
                        ),
                        status_code=400,
                    )

        return params

    def transform_responses_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> dict:
        """Anthropic-only `cache_control` marks become `prompt_cache_breakpoint` on the same block
        where the deployment reads them (gpt-5.6 and newer on OpenAI's API, or a host opted in
        through `prompt_cache_options`) and are stripped everywhere else, because OpenAI's
        Responses API rejects unknown fields on input content blocks with HTTP 400
        ("Unknown parameter: 'input[0].content[0].cache_control'").
        """

        request_params: Final = cast(  # cast-ok: the base signature leaves the params bag untyped
            "Mapping[str, object]", response_api_optional_request_params
        )
        placement: Final = self._system_item_placement(model, input, request_params, litellm_params)
        placed: Final = (
            None
            if placement is None
            else system_first_input_and_params(self._validate_input_param(input), request_params, placement)
        )
        placed_input: Final = input if placed is None else placed[0]
        placed_params: Final = request_params if placed is None else placed[1]
        replay_safe_input, sanitized_tools = self._prepared_input_and_tools(
            model=model,
            input=placed_input,
            tools=response_api_optional_request_params.get("tools"),
            litellm_params=litellm_params,
            prompt_cache_options=request_params.get("prompt_cache_options"),
        )
        if sanitized_tools is not None:
            response_api_optional_request_params["tools"] = sanitized_tools
        tools_override: Final[Mapping[str, object]] = {} if sanitized_tools is None else {"tools": sanitized_tools}
        final_request_params: Final = cast(  # cast-ok: typed dict spread is inferred as Unknown by basedpyright
            dict[str, object],
            {
                "model": model,
                "input": replay_safe_input,
                **placed_params,
                **tools_override,
                **self._daybreak_access_programs_for_deployment(model, request_params, litellm_params),
                **self._prompt_cache_options_with_original_comparison_id(request_params),
            },
        )

        return final_request_params

    def _system_item_placement(
        self,
        model: str,
        input: str | ResponseInputParam,
        request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
    ) -> SystemItemPlacement | None:
        continues_conversation: Final = request_params.get("previous_response_id") is not None
        sets_instructions: Final = bool(request_params.get("instructions"))
        places_system_items_first: Final = (
            self.custom_llm_provider is LlmProviders.OPENAI
            and not self._targets_openai_api(litellm_params)
            and has_instruction_items(
                self._validate_input_param(input), 0 if continues_conversation or sets_instructions else 1
            )
            and declares_system_first(model, LlmProviders.OPENAI.value, deployment_model_info(litellm_params))
        )
        if not places_system_items_first:
            return None
        if continues_conversation:
            return "every_item_in_place"
        if sets_instructions:
            return "leading_block_into_instructions"
        return "leading_block_into_system_item"

    _DEFAULT_DAYBREAK_BLUE_MODELS: Final[Mapping[str, str]] = MappingProxyType(
        {
            "gpt-6-sol": "daybreak_blue",
            "gpt-6-luna": "daybreak_blue",
            "gpt-6-astra": "daybreak_blue",
            "gpt-6.1-sol": "daybreak_blue",
            "gpt-6.1-terra": "daybreak_blue",
            "gpt-6.2-astra": "daybreak_blue",
            "gpt-6.2-sol": "daybreak_blue",
        }
    )
    _DEFAULT_DAYBREAK_RULES: Final[tuple[tuple[str, str], ...]] = tuple(
        sorted(
            _DEFAULT_DAYBREAK_BLUE_MODELS.items(),
            key=lambda key_value_item: len(key_value_item[0]),
            reverse=True,
        )
    )

    @staticmethod
    def _is_truthy_flag(val: object) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("1", "true", "yes", "on")
        return False

    @staticmethod
    @lru_cache(maxsize=32)
    def _compile_daybreak_rules(
        include_defaults: bool,
        config_items: tuple[tuple[str, str], ...] | None,
        safe_json: str | None,
    ) -> tuple[tuple[str, str], ...]:
        merged: dict[str, str] = (
            dict(OpenAIResponsesAPIConfig._DEFAULT_DAYBREAK_BLUE_MODELS)
            if include_defaults
            else {}
        )
        if config_items is not None:
            for k, v in config_items:
                normalized_key = k.strip().lower().removeprefix("openai/")
                if normalized_key:
                    merged[normalized_key] = v.strip()
        if safe_json:
            parsed_map: Final = as_str_mapping(safe_json_loads(safe_json))
            if parsed_map is not None:
                for k, v in parsed_map.items():
                    if isinstance(v, str) and len(k) <= 256 and len(v) <= 64:
                        normalized_key = k.strip().lower().removeprefix("openai/")
                        if normalized_key:
                            merged[normalized_key] = v.strip()
        return tuple(
            sorted(merged.items(), key=lambda key_value_item: len(key_value_item[0]), reverse=True)
        )

    @classmethod
    def _extract_deployment_daybreak_rules(
        cls, litellm_params: GenericLiteLLMParams
    ) -> tuple[tuple[str, str], ...]:
        direct_info: Final = deployment_model_info(litellm_params)
        litellm_meta: Final = as_str_mapping(
            getattr(litellm_params, "litellm_metadata", None)
        )
        meta_info: Final = (
            as_str_mapping(litellm_meta.get("model_info"))
            if litellm_meta is not None
            else None
        )
        if direct_info is None and meta_info is None:
            return ()

        enabled_raw: object = (
            direct_info.get("enable_daybreak_access_programs")
            if direct_info is not None
            else None
        )
        if enabled_raw is None and meta_info is not None:
            enabled_raw = meta_info.get("enable_daybreak_access_programs")
        include_defaults: Final = cls._is_truthy_flag(enabled_raw)

        models_raw: object = (
            direct_info.get("daybreak_models")
            if direct_info is not None
            else None
        )
        if models_raw is None and meta_info is not None:
            models_raw = meta_info.get("daybreak_models")

        if not include_defaults and models_raw is None:
            return ()
        if include_defaults and models_raw is None:
            return cls._DEFAULT_DAYBREAK_RULES

        config_map: Final = as_str_mapping(models_raw)
        config_items: tuple[tuple[str, str], ...] | None = None
        if config_map is not None:
            config_items = tuple(
                (k, v)
                for k, v in config_map.items()
                if isinstance(v, str) and len(k) <= 256 and len(v) <= 64
            )
        safe_json: Final = (
            models_raw
            if (isinstance(models_raw, str) and len(models_raw) <= 16384)
            else None
        )
        if not include_defaults and config_items is None and safe_json is None:
            return ()
        return cls._compile_daybreak_rules(include_defaults, config_items, safe_json)

    def _daybreak_access_programs_for_deployment(
        self,
        model: str,
        params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
    ) -> Mapping[str, object]:
        if self.custom_llm_provider != LlmProviders.OPENAI:
            return {}
        rules: Final = self._extract_deployment_daybreak_rules(litellm_params)
        if not rules:
            return {}
        raw_existing: Final = params.get("access_programs")
        existing_access_programs: Final = as_str_mapping(raw_existing)
        if raw_existing is not None and existing_access_programs is None:
            return {}
        if existing_access_programs is not None and existing_access_programs.get("cyber"):
            return {}
        normalized: Final = (
            self._model_map_lookup_name(model).lower().removeprefix("openai/")
        )
        if not normalized.startswith("gpt-"):
            return {}
        for prefix, tier in rules:
            if normalized == prefix or normalized.startswith(prefix + "-"):
                if tier.lower() in ("", "none"):
                    return {}
                merged_access_programs: dict[str, object] = (
                    {**existing_access_programs, "cyber": tier}
                    if existing_access_programs is not None
                    else {"cyber": tier}
                )
                return {"access_programs": merged_access_programs}
        return {}

    def transform_extra_body(
        self,
        extra_body: Mapping[str, object],
        request: Mapping[str, object],
        model: str,
        litellm_params: GenericLiteLLMParams,
    ) -> Mapping[str, object]:
        return {**extra_body, **self._prompt_cache_options_with_original_comparison_id(extra_body)}

    def _prompt_cache_options_with_original_comparison_id(self, params: Mapping[str, object]) -> Mapping[str, object]:
        options: Final = as_str_mapping(params.get("prompt_cache_options"))
        comparison_response_id: Final = None if options is None else options.get("comparison_response_id")
        if (
            self.custom_llm_provider != LlmProviders.OPENAI
            or options is None
            or not isinstance(comparison_response_id, str)
            or not comparison_response_id.startswith("resp_")
        ):
            return {}
        decoded_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(comparison_response_id)
        decoded_provider: Final = decoded_id.get("custom_llm_provider")
        original_response_id: Final = decoded_id.get("response_id", comparison_response_id)
        rebuilt_envelope: Final = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            {"id": original_response_id}, decoded_provider, {"model_info": {"id": decoded_id.get("model_id")}}
        )
        if (
            decoded_provider != LlmProviders.OPENAI
            or original_response_id == comparison_response_id
            or rebuilt_envelope.get("id") != comparison_response_id
        ):
            return {}
        return {"prompt_cache_options": {**options, "comparison_response_id": original_response_id}}

    def _prepared_input_and_tools(
        self,
        model: str,
        input: str | ResponseInputParam,
        tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None,
        litellm_params: GenericLiteLLMParams,
        prompt_cache_options: object = None,
    ) -> tuple[str | ResponseInputParam, Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None]:
        validated_input: Final = self._validate_input_param(
            self._drop_bridge_minted_items(input), drop_params=drops_params(litellm_params)
        )
        reads_breakpoints: Final = self._reads_prompt_cache_breakpoints(
            model=model, litellm_params=litellm_params, prompt_cache_options=prompt_cache_options
        )
        marker_safe_input: Final = self._input_with_wire_safe_prompt_cache_breakpoints(
            model=model, input=validated_input, litellm_params=litellm_params, reads_breakpoints=reads_breakpoints
        )
        maps_anthropic_tool_search: Final = self._targets_openai_api(litellm_params) and any(
            is_anthropic_tool_search_chat_tool(tool) for tool in tools or ()
        )
        mapped_tools: Final = (
            self._tools_for_openai_tool_search(model=model, tools=tools, litellm_params=litellm_params)
            if maps_anthropic_tool_search
            else tools
        )
        stripped_input, stripped_tools = self.remove_cache_control_flag_from_input_and_tools(
            model=model,
            input=self._replayable_input(marker_safe_input, reads_breakpoints, maps_anthropic_tool_search),
            tools=mapped_tools,
        )
        object_schema_tools: Final = self._tools_with_object_parameters(model=model, tools=stripped_tools)
        sanitized_tools: Final = self._sanitized_tool_schemas_for_openai(
            model=model, tools=object_schema_tools, litellm_params=litellm_params
        )
        return self._drop_foreign_tool_call_item_ids(stripped_input), sanitized_tools

    def _replayable_input(
        self, input: str | ResponseInputParam, reads_breakpoints: bool, maps_anthropic_tool_search: bool
    ) -> str | ResponseInputParam:
        marked_input: Final = (
            self._input_with_prompt_cache_breakpoints(input, self._cache_control_breakpoint_for())
            if reads_breakpoints
            else input
        )
        if not maps_anthropic_tool_search:
            return marked_input
        return input_without_unanswered_anthropic_tool_search_calls(marked_input)

    def _input_with_wire_safe_prompt_cache_breakpoints(
        self,
        model: str,
        input: str | ResponseInputParam,
        litellm_params: GenericLiteLLMParams,
        reads_breakpoints: bool,
    ) -> str | ResponseInputParam:
        if not isinstance(input, list) or not drops_params(litellm_params):
            return input
        known_support: Final = self._prompt_cache_breakpoint_support(model=model, litellm_params=litellm_params)
        to_wire: Final = (
            self._prompt_cache_breakpoint_to_wire(litellm_params, reads_breakpoints, known_support)
            if reads_breakpoints or known_support is not False
            else None
        )
        wire_safe_items: Final = tuple(_item_with_wire_safe_prompt_cache_breakpoints(item, to_wire) for item in input)
        if _same_objects(wire_safe_items, input):
            return input
        wire_safe_input: Final = list(wire_safe_items)
        return cast("ResponseInputParam", wire_safe_input)  # cast-ok: items keep their shape, minus a rejected marker

    def _prompt_cache_breakpoint_to_wire(
        self, litellm_params: GenericLiteLLMParams, reads_breakpoints: bool, known_support: bool | None
    ) -> Callable[[object], object]:
        opted_in_openai_host: Final = reads_breakpoints and self.custom_llm_provider == LlmProviders.OPENAI
        known_openai_reader: Final = known_support is True and self._targets_openai_api(litellm_params)
        if opted_in_openai_host or known_openai_reader:
            return partial(prompt_cache_breakpoint_for_wire, drop_params=True)
        return whole_prompt_cache_breakpoint_or_none

    def _prompt_cache_breakpoint_support(self, model: str, litellm_params: GenericLiteLLMParams) -> bool | None:
        return deployment_prompt_cache_breakpoint_support(
            model, _provider_name(self.custom_llm_provider), litellm_params
        )

    def _targets_openai_api(self, litellm_params: GenericLiteLLMParams) -> bool:
        host: Final = _DeploymentHost.model_validate(litellm_params)
        return self.custom_llm_provider == LlmProviders.OPENAI and targets_openai_api(host.api_base or host.base_url)

    @staticmethod
    def _tools_for_openai_tool_search(
        model: str, tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None, litellm_params: GenericLiteLLMParams
    ) -> Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None:
        if tools is None or not any(is_anthropic_tool_search_chat_tool(tool) for tool in tools):
            return tools
        callers_own_search: Final = any(is_openai_tool_search_tool(tool) for tool in tools)
        if callers_own_search or not drops_params(litellm_params) or _runs_tool_search(model, tools):
            return tools_with_anthropic_tool_search_mapped(tools)
        verbose_logger.warning(
            "Dropping tool search under drop_params: OpenAI model '%s' cannot run it or no tool is deferred, so every "
            "tool loads up front.",
            model,
        )
        return tuple(_without_defer_loading(tool) for tool in tools_without_anthropic_tool_search(tools))

    def _reads_prompt_cache_breakpoints(
        self, model: str, litellm_params: GenericLiteLLMParams, prompt_cache_options: object
    ) -> bool:
        host: Final = _DeploymentHost.model_validate(litellm_params)
        return AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model=model,
            custom_llm_provider=_provider_name(self.custom_llm_provider),
            api_base=host.api_base or host.base_url,
            prompt_cache_options=prompt_cache_options,
            model_info=deployment_model_info(litellm_params),
        )

    def _cache_control_breakpoint_for(self) -> _BreakpointFor:
        if self.custom_llm_provider == LlmProviders.OPENAI:
            return responses_prompt_cache_breakpoint_for
        return default_ttl_prompt_cache_breakpoint_for

    @staticmethod
    def _input_with_prompt_cache_breakpoints(
        input: str | ResponseInputParam, breakpoint_for: _BreakpointFor
    ) -> str | ResponseInputParam:
        if not isinstance(input, list):
            return input
        marked_items: Final = [_item_with_prompt_cache_breakpoints(item, breakpoint_for) for item in input]
        return cast("ResponseInputParam", marked_items)  # cast-ok: items keep their shape, marks renamed in place

    def _tools_with_object_parameters(
        self, model: str, tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None
    ) -> Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None:
        """Decode tool schemas handed over already JSON-encoded, which the Responses validator
        rejects with a 400 naming the routed model rather than the tool. A null or absent schema
        is left alone because the API accepts both."""
        if tools is None:
            return None
        decoded: Final = [
            self._tool_with_object_parameters(model=model, index=index, tool=tool) for index, tool in enumerate(tools)
        ]
        return cast("Sequence[ALL_RESPONSES_API_TOOL_PARAMS]", decoded)  # cast-ok: dict spread keeps each tool's shape

    def _tool_with_object_parameters(self, model: str, index: int, tool: object) -> object:
        if not isinstance(tool, dict) or tool.get("parameters") is None:
            return tool
        parameters: Final = tool["parameters"]
        if isinstance(parameters, dict):
            return tool
        decoded: Final = safe_json_loads(parameters) if isinstance(parameters, str) else None
        if isinstance(decoded, dict):
            return {**tool, "parameters": decoded}
        raise litellm.BadRequestError(
            message=(
                f"Invalid type for 'tools[{index}].parameters': expected an object, "
                f"but got {type(parameters).__name__} instead."
            ),
            model=model,
            llm_provider=self.custom_llm_provider,
        )

    def remove_cache_control_flag_from_input_and_tools(
        self,
        model: str,  # allows overrides to selectively run this
        input: str | ResponseInputParam,
        tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None = None,
    ) -> tuple[
        str | ResponseInputParam,
        Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None,
    ]:
        """Sibling of `remove_cache_control_flag_from_messages_and_tools` on
        the chat path. Strips Anthropic-only `cache_control` markers from
        Responses API input content blocks and tools.

        `filter_value_from_dict` deletes the key in place and recurses, so each
        item is copied first: the caller keeps its own input list and may reuse
        it on a provider that does support prompt caching.
        """
        new_input: Final = (
            cast(  # cast-ok: the comprehension rebuilds the input item for item
                ResponseInputParam,
                [without_cache_control(item) for item in input],
            )
            if isinstance(input, list)
            else input
        )

        new_tools: Final = (
            cast(  # cast-ok: the comprehension rebuilds the tool list item for item
                Sequence[ALL_RESPONSES_API_TOOL_PARAMS],
                [without_cache_control(tool) for tool in tools],
            )
            if tools is not None
            else None
        )

        return new_input, new_tools

    def _drop_bridge_minted_items(self, input: str | ResponseInputParam) -> str | ResponseInputParam:
        if not isinstance(input, list):
            return input
        drops_minted_reasoning: Final = self.custom_llm_provider in _PROVIDERS_REPLAYING_ONLY_THEIR_OWN_REASONING
        replayable_items: Final = [
            item
            for item in input
            if not is_gemini_web_search_call(item)
            and not (drops_minted_reasoning and is_litellm_minted_reasoning_item(item))
        ]
        return cast("ResponseInputParam", replayable_items)  # cast-ok: the surviving items keep their shape

    def _drop_foreign_tool_call_item_ids(self, input: str | ResponseInputParam) -> str | ResponseInputParam:
        if self.custom_llm_provider not in _PROVIDERS_VALIDATING_TOOL_CALL_ITEM_IDS or not isinstance(input, list):
            return input
        sanitized_items: Final = [self._without_foreign_tool_call_item_id(item) for item in input]
        return cast("ResponseInputParam", sanitized_items)  # cast-ok: items keep their shape, minus a rejected id

    @staticmethod
    def _without_foreign_tool_call_item_id(item: object) -> object:
        fields: Final = _json_object_or_none(item)
        if fields is None:
            return item
        item_type: Final = fields.get("type")
        item_id: Final = fields.get("id")
        genuine_prefix: Final = TOOL_CALL_ITEM_ID_PREFIX_BY_TYPE.get(item_type) if isinstance(item_type, str) else None
        if genuine_prefix is None or not isinstance(item_id, str) or item_id.startswith(genuine_prefix):
            return item
        return {key: value for key, value in fields.items() if key != "id"}

    def _sanitized_tool_schemas_for_openai(
        self,
        model: str,
        tools: Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None,
        litellm_params: GenericLiteLLMParams,
    ) -> Sequence[ALL_RESPONSES_API_TOOL_PARAMS] | None:
        """Rewrite tool schemas only where OpenAI's validator rejects them.

        Every model family refuses a ``pattern`` Python's ``re`` cannot compile,
        while top-level schema combinators are flattened only for the families
        whose validator rejects them: OpenAI-compatible backends reusing this
        config (and the ChatGPT backend Codex talks to natively) accept them,
        and so do GPT-5 and later models, which also call tools better with the
        union intact. Codex wraps MCP tools inside namespace entries, so nested
        ``tools`` arrays are walked too. Azure OpenAI shares the validator but
        names deployments arbitrarily, so the router's declared
        ``model_info.base_model`` wins over the deployment name and an
        unrecognized name without one keeps its combinators.
        """
        if tools is None or self.custom_llm_provider not in _PROVIDERS_WITH_OPENAI_SCHEMA_VALIDATOR:
            return tools
        gate_model: Final = self._combinator_gate_model(model=model, litellm_params=litellm_params)
        sanitize: Final = (
            flatten_combinators_and_drop_non_python_regex_patterns
            if self._rejects_top_level_schema_combinators(gate_model)
            else drop_non_python_regex_patterns
        )
        sanitized: Final = self._sanitized_tools(tools, sanitize)
        return cast("Sequence[ALL_RESPONSES_API_TOOL_PARAMS]", sanitized)  # cast-ok: spread keeps each tool's shape

    @staticmethod
    def _rejects_top_level_schema_combinators(model: str) -> bool:
        bare_model: Final = model.split("/")[-1]
        base_model: Final = bare_model.split(":")[1] if bare_model.startswith("ft:") else bare_model
        return base_model.startswith(_MODEL_FAMILIES_REJECTING_TOP_LEVEL_SCHEMA_COMBINATORS)

    @staticmethod
    def _combinator_gate_model(model: str, litellm_params: GenericLiteLLMParams) -> str:
        model_info: Final[object] = getattr(litellm_params, "model_info", None)
        base_model: Final[object] = model_info.get("base_model") if isinstance(model_info, dict) else None
        return base_model if isinstance(base_model, str) and base_model else model

    @staticmethod
    def _sanitized_tool_entry(
        entry: Mapping[str, object],
        sanitize: Callable[[Mapping[str, object]], Mapping[str, object]],
    ) -> Mapping[str, object]:
        parameters: Final = entry.get("parameters")
        nested_tools: Final = entry.get("tools")
        sanitized_parameters: Final = sanitize(parameters) if isinstance(parameters, dict) else parameters
        sanitized_nested_tools: Final = (
            OpenAIResponsesAPIConfig._sanitized_tools(nested_tools, sanitize)
            if isinstance(nested_tools, list)
            else nested_tools
        )
        parameters_update: Final = (
            MappingProxyType({"parameters": sanitized_parameters})
            if sanitized_parameters is not parameters
            else _NO_TOOL_UPDATE
        )
        tools_update: Final = (
            MappingProxyType({"tools": sanitized_nested_tools})
            if sanitized_nested_tools is not nested_tools
            else _NO_TOOL_UPDATE
        )
        if not parameters_update and not tools_update:
            return entry
        return {**entry, **parameters_update, **tools_update}

    @staticmethod
    def _sanitized_tools(
        tools: Sequence[object],
        sanitize: Callable[[Mapping[str, object]], Mapping[str, object]],
    ) -> Sequence[object]:
        sanitized: Final = [
            OpenAIResponsesAPIConfig._sanitized_tool_entry(item, sanitize) if isinstance(item, dict) else item
            for item in tools
        ]
        return tools if all(new is old for new, old in zip(sanitized, tools, strict=True)) else sanitized

    def _validate_input_param(
        self, input: str | ResponseInputParam, *, drop_params: bool = False
    ) -> str | ResponseInputParam:
        """
        Ensure all input fields if pydantic are converted to dict

        OpenAI API Fails when we try to JSON dumps specific input pydantic fields.
        This function ensures all input fields are converted to dict.
        """
        if isinstance(input, list):
            validated_input: Final = []
            for item in input:
                # if it's pydantic, convert to dict
                if isinstance(item, BaseModel):
                    validated_input.append(
                        replayable_responses_item(item.model_dump(exclude_none=True), drops_set_created_by=drop_params)
                    )
                elif isinstance(item, dict):
                    validated_input.append(
                        replayable_responses_item(
                            self._handle_reasoning_item(cast(dict[str, object], item))
                            if item.get("type") == "reasoning"
                            else item,
                            drops_set_created_by=drop_params,
                        )
                    )
                else:
                    validated_input.append(item)
            return validated_input
        # Input is expected to be either str or List, no single BaseModel expected
        return input

    def _handle_reasoning_item(self, item: dict[str, object]) -> Mapping[str, object]:
        """
        Handle reasoning items specifically to filter out status=None using OpenAI's model.
        Issue: https://github.com/BerriAI/litellm/issues/13484
        OpenAI API does not accept ReasoningItem(status=None), so we need to:
        1. Check if the item is a reasoning type
        2. Create a ResponseReasoningItem object with the item data
        3. Convert it back to dict with exclude_none=True to filter None values
        """
        if item.get("type") == "reasoning":
            try:
                # Ensure required fields are present for ResponseReasoningItem
                item_data: Final = dict(item)
                if "summary" not in item_data:
                    item_data["summary"] = _reasoning_summary(item_data.get("reasoning_content", ""))

                # Create ResponseReasoningItem object from the item data
                reasoning_item: Final = ResponseReasoningItem.model_validate(item_data)

                # Convert back to dict with exclude_none=True to exclude None fields
                dict_reasoning_item: Final = reasoning_item.model_dump(exclude_none=True)

                return dict_reasoning_item
            except Exception as e:
                verbose_logger.debug("Failed to create ResponseReasoningItem, falling back to manual filtering: %s", e)
                # Fallback: manually filter out known None fields
                filtered_item: Final = {
                    k: v
                    for k, v in item.items()
                    if v is not None or k not in {"status", "content", "encrypted_content"}
                }
                return filtered_item
        return item

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """No transform applied since outputs are in OpenAI spec already"""
        try:
            logging_obj.post_call(
                original_response=raw_response.text,
                additional_args={"complete_input_dict": {}},
            )
            raw_response_json: Final = _RAW_RESPONSE_JSON.validate_python(raw_response.json())
            raw_response_json["created_at"] = safe_convert_created_field(raw_response_json["created_at"])
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        raw_response_headers: Final = dict(raw_response.headers)
        processed_headers: Final = process_response_headers(raw_response_headers)
        try:
            response = ResponsesAPIResponse.model_validate(raw_response_json)
        except ValidationError:
            verbose_logger.debug(
                "Error constructing ResponsesAPIResponse: %s, using model_construct", raw_response_json
            )
            response = ResponsesAPIResponse.model_construct(**raw_response_json)

        # Store processed headers in additional_headers so they get returned to the client
        response.hidden_params["additional_headers"] = processed_headers
        response.hidden_params["headers"] = raw_response_headers
        return response

    def validate_environment(self, headers: dict, model: str, litellm_params: GenericLiteLLMParams | None) -> dict:
        litellm_params = litellm_params or GenericLiteLLMParams()
        api_key = litellm_params.api_key or litellm.api_key or litellm.openai_key or get_secret_str("OPENAI_API_KEY")
        headers.setdefault("Content-Type", "application/json")
        workload_identity_config: Final = (
            resolve_openai_workload_identity_config(
                api_key=api_key,
                api_base=litellm_params.api_base,
                litellm_params=litellm_params.model_dump(include=set(OPENAI_WIF_KWARGS_KEYS)),
            )
            if self.custom_llm_provider is LlmProviders.OPENAI
            else None
        )
        if workload_identity_config is not None:
            headers["Authorization"] = f"Bearer {get_workload_identity_bearer_token(workload_identity_config)}"
            return headers
        headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Get the endpoint for OpenAI responses API
        """
        api_base = (
            api_base
            or litellm.api_base
            or get_secret_str("OPENAI_BASE_URL")
            or get_secret_str("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        )

        return join_api_base(api_base, "responses")

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: dict,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIStreamingResponse:
        """
        Transform a parsed streaming response chunk into a ResponsesAPIStreamingResponse
        """
        # Convert the dictionary to a properly typed ResponsesAPIStreamingResponse
        verbose_logger.debug("Raw OpenAI Chunk=%s", parsed_chunk)
        event_type: Final = str(parsed_chunk.get("type"))
        event_pydantic_model: Final = OpenAIResponsesAPIConfig.get_event_model_class(event_type=event_type)
        # Some OpenAI-compatible providers send error.code: null; coalesce so validation succeeds.
        try:
            error_obj: Final = parsed_chunk.get("error")
            if isinstance(error_obj, dict) and error_obj.get("code") is None:
                parsed_chunk = dict(parsed_chunk)
                parsed_chunk["error"] = dict(error_obj)
                parsed_chunk["error"]["code"] = "unknown_error"
        except Exception:
            verbose_logger.debug("Failed to coalesce error.code in parsed_chunk")

        try:
            return event_pydantic_model(**parsed_chunk)
        except ValidationError:
            verbose_logger.debug(
                "Pydantic validation failed for %s with chunk %s, falling back to model_construct",
                event_pydantic_model.__name__,
                parsed_chunk,
            )
            return event_pydantic_model.model_construct(**parsed_chunk)

    @staticmethod
    def parse_terminal_event_from_stream_chunks(all_chunks: Sequence[str]) -> ResponsesTerminalEvent | None:
        for chunk_str in reversed(all_chunks):
            for event_model in (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent):
                try:
                    return event_model.model_validate_json(chunk_str.removeprefix("data: "))
                except ValueError:
                    continue
        return None

    @staticmethod
    def parse_terminal_response_from_stream_chunks(all_chunks: Sequence[str]) -> ResponsesAPIResponse | None:
        terminal_event: Final = OpenAIResponsesAPIConfig.parse_terminal_event_from_stream_chunks(all_chunks)
        return None if terminal_event is None else terminal_event.response

    @staticmethod
    def get_event_model_class(event_type: str) -> type[BaseLiteLLMOpenAIResponseObject]:
        """
        Returns the appropriate event model class based on the event type.

        Args:
            event_type (str): The type of event from the response chunk

        Returns:
            Any: The corresponding event model class

        Raises:
            ValueError: If the event type is unknown
        """
        event_models: Final = {
            ResponsesAPIStreamEvents.RESPONSE_CREATED: ResponseCreatedEvent,
            ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS: ResponseInProgressEvent,
            ResponsesAPIStreamEvents.RESPONSE_COMPLETED: ResponseCompletedEvent,
            ResponsesAPIStreamEvents.RESPONSE_FAILED: ResponseFailedEvent,
            ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE: ResponseIncompleteEvent,
            ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED: OutputItemAddedEvent,
            ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE: OutputItemDoneEvent,
            ResponsesAPIStreamEvents.CONTENT_PART_ADDED: ContentPartAddedEvent,
            ResponsesAPIStreamEvents.CONTENT_PART_DONE: ContentPartDoneEvent,
            ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA: OutputTextDeltaEvent,
            ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED: OutputTextAnnotationAddedEvent,
            ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE: OutputTextDoneEvent,
            ResponsesAPIStreamEvents.REFUSAL_DELTA: RefusalDeltaEvent,
            ResponsesAPIStreamEvents.REFUSAL_DONE: RefusalDoneEvent,
            ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA: FunctionCallArgumentsDeltaEvent,
            ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE: FunctionCallArgumentsDoneEvent,
            ResponsesAPIStreamEvents.FILE_SEARCH_CALL_IN_PROGRESS: FileSearchCallInProgressEvent,
            ResponsesAPIStreamEvents.FILE_SEARCH_CALL_SEARCHING: FileSearchCallSearchingEvent,
            ResponsesAPIStreamEvents.FILE_SEARCH_CALL_COMPLETED: FileSearchCallCompletedEvent,
            ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS: WebSearchCallInProgressEvent,
            ResponsesAPIStreamEvents.WEB_SEARCH_CALL_SEARCHING: WebSearchCallSearchingEvent,
            ResponsesAPIStreamEvents.WEB_SEARCH_CALL_COMPLETED: WebSearchCallCompletedEvent,
            ResponsesAPIStreamEvents.MCP_LIST_TOOLS_IN_PROGRESS: MCPListToolsInProgressEvent,
            ResponsesAPIStreamEvents.MCP_LIST_TOOLS_COMPLETED: MCPListToolsCompletedEvent,
            ResponsesAPIStreamEvents.MCP_LIST_TOOLS_FAILED: MCPListToolsFailedEvent,
            ResponsesAPIStreamEvents.MCP_CALL_IN_PROGRESS: MCPCallInProgressEvent,
            ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA: MCPCallArgumentsDeltaEvent,
            ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DONE: MCPCallArgumentsDoneEvent,
            ResponsesAPIStreamEvents.MCP_CALL_COMPLETED: MCPCallCompletedEvent,
            ResponsesAPIStreamEvents.MCP_CALL_FAILED: MCPCallFailedEvent,
            ResponsesAPIStreamEvents.IMAGE_GENERATION_PARTIAL_IMAGE: ImageGenerationPartialImageEvent,
            ResponsesAPIStreamEvents.ERROR: ErrorEvent,
            # Shell tool events: passthrough as GenericEvent so payload is preserved
            ResponsesAPIStreamEvents.SHELL_CALL_IN_PROGRESS: GenericEvent,
            ResponsesAPIStreamEvents.SHELL_CALL_COMPLETED: GenericEvent,
            ResponsesAPIStreamEvents.SHELL_CALL_OUTPUT: GenericEvent,
        }

        model_class: Final = event_models.get(cast(ResponsesAPIStreamEvents, event_type))
        if not model_class:
            return GenericEvent

        return model_class

    def should_fake_stream(
        self,
        model: str | None,
        stream: bool | None,
        custom_llm_provider: str | None = None,
    ) -> bool:
        if stream is not True:
            return False
        if model is not None:
            try:
                if (
                    litellm.utils.supports_native_streaming(
                        model=model,
                        custom_llm_provider=custom_llm_provider,
                    )
                    is False
                ):
                    return True
            except Exception as e:
                verbose_logger.debug("Error getting model info in OpenAIResponsesAPIConfig: %s", e)
        return False

    def starts_background_runs(self, model: str, api_base: str | None) -> bool:
        served_from: Final = (
            self.get_complete_url(api_base, {}) if self.custom_llm_provider is LlmProviders.OPENAI else api_base
        )
        return served_from is not None and (is_openai_backed_api_base(served_from) or is_azure_openai_host(served_from))

    def supports_native_websocket(self) -> bool:
        """OpenAI supports native WebSocket for Responses API"""
        return True

    #########################################################
    ########## DELETE RESPONSE API TRANSFORMATION ##############
    #########################################################
    def transform_delete_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, object]]:
        """
        Transform the delete response API request into a URL and data

        OpenAI API expects the following request
        - DELETE /v1/responses/{response_id}
        """
        encoded_response_id: Final = encode_url_path_segment(response_id, field_name="response_id")
        url: Final = f"{api_base}/{encoded_response_id}"
        data: Final[dict[str, object]] = {}
        return url, data

    def transform_delete_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> DeleteResponseResult:
        """
        Transform the delete response API response into a DeleteResponseResult
        """
        try:
            raw_response_json: Final = _delete_response_body(raw_response)
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        return DeleteResponseResult(**raw_response_json)

    #########################################################
    ########## GET RESPONSE API TRANSFORMATION ###############
    #########################################################
    def transform_get_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, str]]:
        """
        Transform the get response API request into a URL and data

        OpenAI API expects the following request
        - GET /v1/responses/{response_id}
        """
        encoded_response_id: Final = encode_url_path_segment(response_id, field_name="response_id")
        url: Final = f"{api_base}/{encoded_response_id}"
        data: Final[dict[str, str]] = {}
        return url, data

    def transform_get_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """
        Transform the get response API response into a ResponsesAPIResponse
        """
        try:
            raw_response_json: Final = _json_object_body(raw_response)
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        raw_response_headers: Final = dict(raw_response.headers)
        processed_headers: Final = process_response_headers(raw_response_headers)
        response: Final = ResponsesAPIResponse.model_validate(raw_response_json)
        response.hidden_params["additional_headers"] = processed_headers
        response.hidden_params["headers"] = raw_response_headers

        return response

    #########################################################
    ########## LIST INPUT ITEMS TRANSFORMATION #############
    #########################################################
    def transform_list_input_items_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
        after: str | None = None,
        before: str | None = None,
        include: list[str] | None = None,
        limit: int = 20,
        order: Literal["asc", "desc"] = "desc",
    ) -> tuple[str, dict[str, object]]:
        encoded_response_id: Final = encode_url_path_segment(response_id, field_name="response_id")
        url: Final = join_api_base(api_base, f"{encoded_response_id}/input_items")
        return url, list_input_items_query_params(after=after, before=before, include=include, limit=limit, order=order)

    def transform_list_input_items_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> dict[str, object]:
        try:
            return _json_object_body(raw_response)
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)

    #########################################################
    ########## CANCEL RESPONSE API TRANSFORMATION ##########
    #########################################################
    def transform_cancel_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[str, dict[str, object]]:
        """
        Transform the cancel response API request into a URL and data

        OpenAI API expects the following request
        - POST /v1/responses/{response_id}/cancel
        """
        encoded_response_id: Final = encode_url_path_segment(response_id, field_name="response_id")
        url: Final = join_api_base(api_base, f"{encoded_response_id}/cancel")
        data: Final[dict[str, object]] = {}
        return url, data

    def transform_cancel_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """
        Transform the cancel response API response into a ResponsesAPIResponse
        """
        try:
            raw_response_json: Final = _json_object_body(raw_response)
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        raw_response_headers: Final = dict(raw_response.headers)
        processed_headers: Final = process_response_headers(raw_response_headers)

        response: Final = ResponsesAPIResponse.model_validate(raw_response_json)
        response.hidden_params["additional_headers"] = processed_headers
        response.hidden_params["headers"] = raw_response_headers

        return response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: inherited contract
    ) -> BaseLLMException:
        decoded: Final = _decoded_error_body(error_message)
        nested: Final = _nested_error_object(decoded)
        exception_class: Final = (
            RelayOnlyBodyLLMException if decoded is not None and nested is None else self.error_exception_class
        )
        raise exception_class(
            status_code=status_code,
            message=error_message,
            headers=headers,
            body=decoded if nested is None else nested,
        )

    #########################################################
    ########## COMPACT RESPONSE API TRANSFORMATION ##########
    #########################################################
    def compact_url(self, api_base: str) -> str:
        parsed_url: Final = httpx.URL(api_base)
        return str(parsed_url.copy_with(path=parsed_url.path.rstrip("/") + "/compact"))

    def compact_dropped_params(self, litellm_params: GenericLiteLLMParams) -> frozenset[str]:
        if self.custom_llm_provider not in _PROVIDERS_WITH_STRICT_COMPACT_PARAMS:
            return frozenset()
        if drops_params(litellm_params):
            return _COMPACT_TRACKING_PARAMS | _COMPACT_REJECTED_PARAMS
        return _COMPACT_TRACKING_PARAMS

    def transform_compact_response_api_request(
        self,
        model: str,
        input: str | ResponseInputParam,
        response_api_optional_request_params: dict,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> tuple[str, dict[str, object]]:
        """
        Transform the compact response API request into a URL and data

        OpenAI API expects the following request
        - POST /v1/responses/compact
        """
        url: Final = self.compact_url(api_base)
        dropped_params: Final = self.compact_dropped_params(litellm_params)

        request_params: Final = cast(  # cast-ok: the base signature leaves the params bag untyped
            "Mapping[str, object]", response_api_optional_request_params
        )
        replay_safe_input, sanitized_tools = self._prepared_input_and_tools(
            model=model,
            input=input,
            tools=response_api_optional_request_params.get("tools"),
            litellm_params=litellm_params,
            prompt_cache_options=request_params.get("prompt_cache_options"),
        )
        if sanitized_tools is not None:
            response_api_optional_request_params["tools"] = sanitized_tools
        data: Final = {
            "model": model,
            "input": replay_safe_input,
            **{key: value for key, value in request_params.items() if key not in dropped_params},
        }

        return url, data

    def transform_compact_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """
        Transform the compact response API response into a ResponsesAPIResponse
        """
        try:
            logging_obj.post_call(
                original_response=raw_response.text,
                additional_args={"complete_input_dict": {}},
            )
            raw_response_json: Final = _RAW_RESPONSE_JSON.validate_python(raw_response.json())
            raw_response_json["created_at"] = safe_convert_created_field(raw_response_json["created_at"])
        except Exception:
            raise OpenAIError(message=raw_response.text, status_code=raw_response.status_code)
        raw_response_headers: Final = dict(raw_response.headers)
        processed_headers: Final = process_response_headers(raw_response_headers)

        try:
            response = ResponsesAPIResponse.model_validate(raw_response_json)
        except ValidationError:
            verbose_logger.debug(
                "Error constructing ResponsesAPIResponse: %s, using model_construct", raw_response_json
            )
            response = ResponsesAPIResponse.model_construct(**raw_response_json)

        response.hidden_params["additional_headers"] = processed_headers
        response.hidden_params["headers"] = raw_response_headers

        return response
