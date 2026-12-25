import copy
import enum
import re
from collections.abc import AsyncIterator, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast
from urllib.parse import quote

import httpx
from httpx import Response
from pydantic import TypeAdapter, ValidationError
from typing_extensions import assert_never

import litellm
from litellm._logging import WarningLogger, verbose_logger
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.integrations.anthropic_cache_control_hook import (
    AnthropicCacheControlHook,
    declared_prompt_cache_breakpoint,
    routed_model_info,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    content_parts,
    convert_content_list_to_str,
    drop_tool_reference_parts_from_tool_messages,
    filter_value_from_dict,
    is_pdf_file_part,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    prompt_cache_breakpoint_for_wire,
    with_prompt_cache_breakpoint,
)
from litellm.litellm_core_utils.reasoning_effort_capability import (
    REASONING_EFFORT_ADVERTISEMENT_ORDER,
    declared_reasoning_efforts,
)
from litellm.litellm_core_utils.reasoning_effort_utils import (
    REASONING_PARAMS,
    warn_dropped_reasoning,
    warn_dropped_reasoning_params,
)
from litellm.llms.azure.common_utils import BaseAzureLLM
from litellm.llms.azure_ai.common_utils import (
    CHAT_COMPLETIONS_PATH,
    OPENAI_V1_PATH,
    AzureFoundryModelInfo,
    api_key_header_for_base,
    foundry_project_root,
    foundry_v1_root,
    is_foundry_model_inference_base,
    is_openai_v1_resource_base,
    with_foundry_project_scope,
    without_api_version,
)
from litellm.llms.base_llm.chat.transformation import LiteLLMLoggingObj
from litellm.llms.fireworks_ai.common_utils import AZURE_FOUNDRY_FIREWORKS_MODEL_ID_PREFIX
from litellm.llms.openai.chat.gpt_reasoning_transformation import (
    OpenAIGPT5Config,
    refuses_tool_choice_without_the_flag,
)
from litellm.llms.openai.common_utils import drop_params_from_unprocessable_entity_error
from litellm.llms.openai.openai import OpenAIChatCompletionResponseIterator, OpenAIConfig
from litellm.llms.xai.chat.transformation import XAIChatConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, PromptCacheBreakpoint
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ModelResponse, ModelResponseStream, ProviderField
from litellm.utils import (
    add_path_to_api_base,
    catalog_with_runtime_registrations,
    has_catalog_entry,
    supports_tool_choice,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


_REQUEST_BODY: Final = TypeAdapter(dict[str, object])


def _is_plain_path_segment(segment: str) -> bool:
    return quote(segment, safe="") == segment and segment.strip(".") != ""


def _request_model(request: Mapping[str, object]) -> str | None:
    model: Final = request.get("model")
    return model if isinstance(model, str) else None


class AzureFoundryErrorStrings(str, enum.Enum):
    SET_EXTRA_PARAMETERS_TO_PASS_THROUGH = "Set extra-parameters to 'pass-through'"


NON_OPENAI_SPEC_MESSAGE_FIELDS: Final = (
    "thinking_blocks",
    "reasoning_content",
    "provider_specific_fields",
    "cache_control",
)

LIST_ONLY_CONTENT_PART_TYPES: Final = frozenset({"image_url", "input_audio"})


def _is_list_only_content_part(part: object) -> bool:
    match part:
        case {"type": str() as part_type} if part_type in LIST_ONLY_CONTENT_PART_TYPES:
            return True
        case _:
            return is_pdf_file_part(part)


def _has_list_only_content_part(message: Mapping[str, object]) -> bool:
    return any(_is_list_only_content_part(part) for part in content_parts(message))


_CONTENT_PARTS_ADAPTER: Final = TypeAdapter(list[dict[str, object]])


def _text_parts(message: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    content: Final = message.get("content")
    if not isinstance(content, list):
        return ()
    try:
        parts: Final = _CONTENT_PARTS_ADAPTER.validate_python(content)
    except ValidationError:
        return ()
    return tuple(part for part in parts if part.get("type") == "text")


def _with_only_text_parts(message: AllMessageValues) -> AllMessageValues:
    if _has_list_only_content_part(message) or not (text_parts := _text_parts(message)):
        return message
    text_only: Final = {**message, "content": list(text_parts)}
    return cast(AllMessageValues, text_only)  # cast-ok: the same message, text parts only


_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _foundry_breakpoint(marker: object) -> PromptCacheBreakpoint | None:
    if prompt_cache_breakpoint_for_wire(marker, drop_params=True) is None:
        return None
    return PromptCacheBreakpoint(mode="explicit")


def _part_with_foundry_breakpoint(part: object) -> object:
    if not isinstance(part, Mapping):
        return part
    fields: Final = _FIELDS.validate_python(part)
    if "prompt_cache_breakpoint" not in fields:
        return fields
    unmarked: Final = {key: value for key, value in fields.items() if key != "prompt_cache_breakpoint"}
    return with_prompt_cache_breakpoint(unmarked, _foundry_breakpoint(fields["prompt_cache_breakpoint"]))


def _with_breakpoints_for_foundry(message: AllMessageValues, drop_params: bool) -> AllMessageValues:
    renamed: Final = AnthropicCacheControlHook.cache_control_as_prompt_cache_breakpoints(_with_only_text_parts(message))
    parts: Final = content_parts(renamed) if drop_params else ()
    if not parts:
        return renamed
    foundry_message: Final = {**renamed, "content": [_part_with_foundry_breakpoint(part) for part in parts]}
    return cast(AllMessageValues, foundry_message)  # cast-ok: the same message, its breakpoints in Foundry's shape


def _deployment_reads_breakpoints(model: str, litellm_params: Mapping[str, object]) -> bool:
    model_info: Final = routed_model_info(litellm_params.get("model_info"))
    declared: Final = declared_prompt_cache_breakpoint(model_info)
    if declared is not None:
        return declared
    base_model: Final = litellm_params.get("base_model")
    named_models: Final = (base_model, model) if isinstance(base_model, str) and base_model else (model,)
    return any(
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(name, "azure_ai", model_info=model_info)
        for name in named_models
    )


_REASONING_CONTENT_MODEL_PREFIXES: Final = (AZURE_FOUNDRY_FIREWORKS_MODEL_ID_PREFIX.casefold(), "kimi-")
_MISTRAL_MODEL_PREFIXES: Final = ("mistral", "ministral", "codestral", "pixtral", "magistral", "devstral")


def _capability_models(model: str, base_model: str | None) -> tuple[str, ...]:
    return tuple(name.removeprefix("azure_ai/") for name in (model, base_model) if name)


def _message_fields_to_strip(model: str, base_model: str | None) -> tuple[str, ...]:
    names: Final = _capability_models(model, base_model)
    if not any(name.casefold().startswith(_REASONING_CONTENT_MODEL_PREFIXES) for name in names):
        return NON_OPENAI_SPEC_MESSAGE_FIELDS
    return tuple(field for field in NON_OPENAI_SPEC_MESSAGE_FIELDS if field != "reasoning_content")


class AzureAIChatCompletionResponseIterator(OpenAIChatCompletionResponseIterator):
    def chunk_parser(self, chunk: dict[str, object]) -> ModelResponseStream:  # mutable-ok: mirrors override contract
        usage: Final = chunk.get("usage")
        if isinstance(usage, dict):
            XAIChatConfig.fold_reasoning_tokens_into_completion(usage)
        return super().chunk_parser(chunk)


class AzureAIGPT5Config(OpenAIGPT5Config):
    @classmethod
    def _model_map_lookup_name(cls, model: str) -> str:
        """Normalise a Foundry routing name to its cost-map key, when the map has one.

        A Foundry deployment and its OpenAI-hosted namesake are different products with
        different capabilities, so ``azure_ai/<model>`` is the entry to read whenever the map
        carries it. Most gpt-5-family names have no ``azure_ai/`` row, though, and prefixing
        those anyway costs them every flag: ``get_llm_provider`` re-resolves an ``azure_ai/``
        name to the azure provider when a global AZURE_AI_API_BASE points at an
        openai.azure.com host, ``azure/<model>`` is not a key either, so the lookup lands
        nowhere and every effort answer degrades to False. A missing key defers to the base
        resolver instead.
        """
        prefixed: Final = model if model.startswith("azure_ai/") else f"azure_ai/{model}"
        return prefixed if prefixed in litellm.model_cost else super()._model_map_lookup_name(model)


azureAIGPT5Config: Final = AzureAIGPT5Config()

_REASONING_EFFORT: Final = "reasoning_effort"
_LEVELS_LEFT_TO_THE_MODEL: Final = frozenset(("default", "auto"))


def _catalog_row(key: str) -> Mapping[str, object] | None:
    catalog: Final = catalog_with_runtime_registrations()
    canonical: Final = GetModelCostMap.loaded_model_cost_map_key(key)
    catalog_row: Final = catalog.get(canonical) if canonical is not None else None
    registered_row: Final = catalog.get(key)
    if catalog_row is None or registered_row is None:
        return registered_row if catalog_row is None else catalog_row
    return {**catalog_row, **registered_row}


def _lacks_capability(model: str, base_model: str | None, capability: str) -> bool:
    name: Final = (base_model or model).removeprefix("azure_ai/").removeprefix("azure/")
    row: Final = _catalog_row(f"azure_ai/{name}")
    declared: Final = row.get(capability) if row is not None else None
    if isinstance(declared, bool):
        return not declared
    return not name.startswith("model_router/") and name.rsplit("/", 1)[-1].casefold().startswith(
        _MISTRAL_MODEL_PREFIXES
    )


def _without_rejected_params(
    mapped_params: Mapping[str, object], model: str, base_model: str | None
) -> dict[str, object]:  # mutable-ok: returned as required by OpenAIConfig
    sendable: Final = {
        param: value
        for param, value in mapped_params.items()
        if param != "stream_options" or not _lacks_capability(model, base_model, "supports_stream_options")
    }
    if "max_completion_tokens" not in sendable or not _lacks_capability(
        model, base_model, "supports_max_completion_tokens"
    ):
        return sendable
    return {
        **{param: value for param, value in sendable.items() if param != "max_completion_tokens"},
        "max_tokens": sendable["max_completion_tokens"],
    }


def _catalog_levels(model: str) -> tuple[str, ...] | None:
    row: Final = _catalog_row(f"azure_ai/{model.removeprefix('azure_ai/')}")
    return declared_reasoning_efforts(row) if row is not None else None


def _catalog_reasoning_efforts(model: str, base_model: str | None) -> tuple[str, ...] | None:
    return next(filter(None, (_catalog_levels(name) for name in (base_model, model) if name)), None)


def _with_reasoning_effort(
    supported_params: Sequence[str], model: str
) -> list[str]:  # mutable-ok: get_supported_openai_params returns a list its callers extend
    if _REASONING_EFFORT in supported_params or not _catalog_levels(model):
        return list(supported_params)
    return [*supported_params, _REASONING_EFFORT]


@dataclass(frozen=True, slots=True)
class _SendReasoningEffort:
    level: str
    dropped_fields: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _LeaveReasoningEffortToModel:
    pass


@dataclass(frozen=True, slots=True)
class _UnsendableReasoningEffort:
    reason: str


def _unsendable_reason(level: object, accepted_levels: tuple[str, ...]) -> str:
    if isinstance(level, str) and level in REASONING_EFFORT_ADVERTISEMENT_ORDER:
        return f"the model catalog lists only {list(accepted_levels)} in its reasoning_effort_levels."
    return f"it is not one of the levels {', '.join(REASONING_EFFORT_ADVERTISEMENT_ORDER)}."


def _foundry_reasoning_effort(
    requested: object, accepted_levels: tuple[str, ...] | None
) -> _SendReasoningEffort | _LeaveReasoningEffortToModel | _UnsendableReasoningEffort:
    fields: Final = as_str_mapping(requested)
    level: Final = fields.get("effort") if fields is not None else requested
    if isinstance(level, str) and level in _LEVELS_LEFT_TO_THE_MODEL:
        return _LeaveReasoningEffortToModel()
    if isinstance(level, str) and (accepted_levels is None or level in accepted_levels):
        return _SendReasoningEffort(level, {key: value for key, value in (fields or {}).items() if key != "effort"})
    return _UnsendableReasoningEffort(
        _unsendable_reason(level, accepted_levels or ())
        if isinstance(level, str)
        else "it names no level such as 'high'."
    )


def _catalog_reasoning_effort_outcome(
    requested: object, model: str, *, base_model: str | None, level_check_waived: bool
) -> _SendReasoningEffort | _LeaveReasoningEffortToModel | _UnsendableReasoningEffort | None:
    catalog_levels: Final = _catalog_reasoning_efforts(model, base_model)
    if catalog_levels is None:
        return None
    return _foundry_reasoning_effort(requested, None if level_check_waived else catalog_levels)


def _reasoning_effort_params(
    non_default_params: dict[str, object],  # mutable-ok: a drop removes the effort from the caller's params
    model: str,
    *,
    base_model: str | None,
    level_check_waived: bool,
    drop_params: bool,
) -> Mapping[str, str]:
    if _REASONING_EFFORT not in non_default_params:
        return {}
    requested: Final = non_default_params[_REASONING_EFFORT]
    outcome: Final = _catalog_reasoning_effort_outcome(
        requested, model, base_model=base_model, level_check_waived=level_check_waived
    )
    match outcome:
        case None:
            return {}
        case _SendReasoningEffort(level=level, dropped_fields=dropped_fields):
            if dropped_fields:
                warn_dropped_reasoning(
                    _REASONING_EFFORT,
                    dropped_fields,
                    model,
                    f"Azure AI Foundry takes only a level name, so only {level!r} is sent.",
                    drop_params_gated=False,
                )
            return {_REASONING_EFFORT: level}
        case _LeaveReasoningEffortToModel():
            non_default_params.pop(_REASONING_EFFORT)
            return {}
        case _UnsendableReasoningEffort(reason=reason) if drop_params:
            warn_dropped_reasoning(_REASONING_EFFORT, requested, model, reason, drop_params_gated=True)
            non_default_params.pop(_REASONING_EFFORT)
            return {}
        case _UnsendableReasoningEffort(reason=reason):
            raise UnsupportedParamsError(
                message=f"azure_ai cannot send reasoning_effort={requested!r} for model={model} because {reason} "
                "To drop it from the call, set `litellm.drop_params=True` or for proxy:\n\n"
                "`litellm_settings:\n drop_params: true`\n",
                llm_provider="azure_ai",
                model=model,
                status_code=400,
            )
        case _:
            assert_never(outcome)


def _chat_param_the_responses_api_lacks(optional_params: Mapping[str, object]) -> str | None:
    n: Final = optional_params.get("n")
    if isinstance(n, int) and n > 1:
        return "n"
    return "seed" if optional_params.get("seed") is not None else None


def _without_tool_choice_when_no_tools(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    if optional_params.get("tools") or optional_params.get("functions"):
        return optional_params
    return {key: value for key, value in optional_params.items() if key != "tool_choice"}


class AzureAIStudioConfig(OpenAIConfig):
    @staticmethod
    def _gpt_5_name(base_model: str | None) -> str | None:
        name: Final = base_model.rsplit("/", 1)[-1] if base_model else None
        return name if name is not None and azureAIGPT5Config.is_model_gpt_5_model(name) else None

    @staticmethod
    def gpt_5_base_model(model: str, base_model: str | None) -> str | None:
        """The deployment name a gpt-5-family base_model stands for, so a custom-named deployment takes the
        params and request shape of the deployment named after its base_model. A deployment named after a
        model LiteLLM knows keeps its own name and request shape, and takes from its base_model only the
        params its own name lacks."""
        if base_model is None or azureAIGPT5Config.is_model_gpt_5_model(model) or has_catalog_entry(model, "azure_ai"):
            return None
        return AzureAIStudioConfig._gpt_5_name(base_model)

    def _params_from_gpt_5_base_model(self, model: str, base_model: str | None) -> frozenset[str]:
        if base_model is None or self._gpt_5_name(base_model) is None:
            return frozenset()
        if azureAIGPT5Config.is_model_gpt_5_model(model) or not has_catalog_entry(model, "azure_ai"):
            return frozenset()
        return frozenset(self.get_supported_openai_params(base_model)) - frozenset(
            self.get_supported_openai_params(model)
        )

    def reasoning_effort_model(self, model: str, base_model: str | None) -> str:
        gpt_5_name: Final = self._gpt_5_name(base_model)
        if gpt_5_name is not None and _REASONING_EFFORT in self._params_from_gpt_5_base_model(model, base_model):
            return gpt_5_name
        return self.gpt_5_base_model(model, base_model) or model

    def _gpt_5_base_model_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: the params mapped here leave the caller's for good
        *,
        model: str,
        base_model: str | None,
        drop_params: bool,
        declared_reasoning_efforts: Collection[str] | None,
        reasoning_drop_logger: WarningLogger,
    ) -> Mapping[str, object]:
        gpt_5_name: Final = self._gpt_5_name(base_model)
        taken: Final = self._params_from_gpt_5_base_model(model, base_model)
        requested: Final = {param: value for param, value in non_default_params.items() if param in taken}
        if gpt_5_name is None or not requested:
            return {}
        for param in requested:
            non_default_params.pop(param)
        sendable: Final = {
            param: value
            for param, value in requested.items()
            if param != _REASONING_EFFORT
            or not isinstance(_foundry_reasoning_effort(value, None), _LeaveReasoningEffortToModel)
        }
        if not sendable:
            return {}
        return azureAIGPT5Config.map_openai_params(
            non_default_params=dict(sendable),
            optional_params={},
            model=gpt_5_name,
            drop_params=drop_params,
            declared_reasoning_efforts=declared_reasoning_efforts,
            reasoning_drop_logger=reasoning_drop_logger,
        )

    @staticmethod
    def raise_if_base_model_bridge_would_drop_a_param(
        optional_params: Mapping[str, object], *, model: str, base_model: str | None, drop_params: bool
    ) -> None:
        if drop_params or AzureAIStudioConfig.gpt_5_base_model(model, base_model) is None:
            return
        param: Final = _chat_param_the_responses_api_lacks(optional_params)
        if param is None:
            return
        raise UnsupportedParamsError(
            message=f"azure_ai/{model} goes to the Responses API because its base_model {base_model} is a "
            f"gpt-5 model, and the Responses API has no `{param}` field. "
            "To drop it, set `litellm.drop_params=True`, pass `drop_params=True`, or for proxy: "
            "`litellm_settings: drop_params: true`.",
            model=model,
            llm_provider="azure_ai",
        )

    def get_supported_openai_params(self, model: str) -> list[str]:
        model_supports_tool_choice = True  # azure ai supports this by default
        if not supports_tool_choice(model=f"azure_ai/{model}"):
            model_supports_tool_choice = False
        supported_params = (
            list(
                azureAIGPT5Config.supported_openai_params(
                    model, refuses_tool_choice=refuses_tool_choice_without_the_flag
                )
            )
            if azureAIGPT5Config.is_model_gpt_5_model(model)
            else _with_reasoning_effort(
                cast(  # cast-ok: OpenAIConfig returns parameter names but leaves the list elements untyped
                    Sequence[str], super().get_supported_openai_params(model)
                ),
                model,
            )
        )
        if not model_supports_tool_choice:
            filtered_supported_params: Final[list[str]] = []
            for param in supported_params:
                if param != "tool_choice":
                    filtered_supported_params.append(param)
            supported_params = filtered_supported_params

        # Filter out unsupported parameters for specific models
        if not self._supports_stop_reason(model):
            supported_params = [param for param in supported_params if param != "stop"]

        return supported_params

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: OpenAIConfig.map_openai_params signature
        optional_params: dict[str, object],  # mutable-ok: OpenAIConfig.map_openai_params signature
        model: str,
        drop_params: bool,
        *,
        declared_reasoning_efforts: Collection[str] | None = None,
        reasoning_drop_logger: WarningLogger = verbose_logger,
        base_model: str | None = None,
        allowed_openai_params: Collection[str] = (),
    ) -> dict[str, object]:  # mutable-ok: OpenAIConfig.map_openai_params signature
        detection_model: Final = self.gpt_5_base_model(model, base_model) or model
        if azureAIGPT5Config.is_model_gpt_5_model(detection_model):
            return azureAIGPT5Config.map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=detection_model,
                drop_params=drop_params,
                declared_reasoning_efforts=declared_reasoning_efforts,
                reasoning_drop_logger=reasoning_drop_logger,
            )
        gpt_5_base_model_params: Final = self._gpt_5_base_model_params(
            non_default_params,
            model=model,
            base_model=base_model,
            drop_params=drop_params,
            declared_reasoning_efforts=declared_reasoning_efforts,
            reasoning_drop_logger=reasoning_drop_logger,
        )
        foundry_effort: Final = _reasoning_effort_params(
            non_default_params,
            model,
            base_model=base_model,
            level_check_waived=bool(declared_reasoning_efforts) or _REASONING_EFFORT in allowed_openai_params,
            drop_params=drop_params or litellm.drop_params is True,
        )
        openai_params: Final[dict[str, object]] = {  # mutable-ok: OpenAIConfig.map_openai_params returns a dict
            **super().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=drop_params,
                reasoning_drop_logger=reasoning_drop_logger,
                declared_reasoning_efforts=declared_reasoning_efforts,
                allowed_openai_params=allowed_openai_params,
            ),
            **foundry_effort,
            **gpt_5_base_model_params,
        }
        mapped_params: Final = _without_rejected_params(openai_params, model, base_model)
        if (
            "gpt-5-chat" not in model.rsplit("/", 1)[-1]
            or "max_tokens" not in mapped_params
            or _lacks_capability(model, base_model, "supports_max_completion_tokens")
        ):
            return mapped_params
        return {
            **{param: value for param, value in mapped_params.items() if param != "max_tokens"},
            "max_completion_tokens": mapped_params.get("max_completion_tokens", mapped_params["max_tokens"]),
        }

    def refuses_reasoning_effort(self, model: str, reasoning_effort: object, *, base_model: str | None) -> bool:
        if azureAIGPT5Config.is_model_gpt_5_model(self.reasoning_effort_model(model, base_model)):
            return False
        return isinstance(
            _catalog_reasoning_effort_outcome(reasoning_effort, model, base_model=base_model, level_check_waived=False),
            _UnsendableReasoningEffort,
        )

    def _supports_stop_reason(self, model: str) -> bool:
        """
        Check if the model supports stop tokens.
        """
        if "grok" in model:
            # Reuse Xai method for Grok model
            xai_config: Final = XAIChatConfig()
            return xai_config.supports_stop_reason(model)
        return True

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        if api_key:
            if api_base and self._should_use_api_key_header(api_base):
                headers["api-key"] = api_key
            else:
                headers["Authorization"] = f"Bearer {api_key}"
        else:
            # No api_key provided — fall back to Azure AD token-based auth
            litellm_params_obj: Final = with_foundry_project_scope(
                GenericLiteLLMParams(**(litellm_params if isinstance(litellm_params, dict) else {})), api_base
            )
            headers = BaseAzureLLM.base_validate_azure_environment(
                headers=headers, litellm_params=litellm_params_obj, prefer_deployment_entra=True
            )

        headers["Content-Type"] = "application/json"

        return headers

    def _should_use_api_key_header(self, api_base: str) -> bool:
        """
        Returns True if the request should use `api-key` header for authentication.
        """
        return api_key_header_for_base(api_base) == "api-key" and not foundry_project_root(httpx.URL(api_base))

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Constructs a complete URL for the API request.

        Args:
        - api_base: Base URL, e.g.,
            "https://litellm8397336933.services.ai.azure.com"
            OR
            "https://litellm8397336933.services.ai.azure.com/models/chat/completions?api-version=2024-05-01-preview"
        - model: Model name.
        - optional_params: Additional query parameters, including "api_version".
        - stream: If streaming is required (optional).

        Returns:
        - A complete URL string, e.g.,
        "https://litellm8397336933.services.ai.azure.com/models/chat/completions?api-version=2024-05-01-preview"
        """
        if api_base is None:
            raise ValueError(
                f"api_base is required for Azure AI Studio. Please set the api_base parameter. Passed `api_base={api_base}`"
            )
        original_url: Final = httpx.URL(api_base)

        # Extract api_version or use default
        api_version: Final = cast(str | None, litellm_params.get("api_version"))

        # Create a new dictionary with existing params
        query_params: Final = dict(original_url.params)

        # Add api_version if needed
        if "api-version" not in query_params and api_version:
            query_params["api-version"] = api_version

        requested_api_version: Final = query_params.get("api-version")
        resource_base: Final = is_openai_v1_resource_base(original_url)
        if (
            resource_base
            and requested_api_version is not None
            and not BaseAzureLLM.is_azure_v1_api_version(requested_api_version)
        ):
            deployment: Final = AzureFoundryModelInfo.get_base_model(model)
            if not _is_plain_path_segment(deployment):
                raise BadRequestError(
                    message=f"azure_ai deployment name {deployment!r} must be one URL path segment made of letters, "
                    "digits, '-', '_', '.', or '~'",
                    model=model,
                    llm_provider="azure_ai",
                )
            deployment_chat_path: Final = "/" + "/".join(("openai", "deployments", deployment, *CHAT_COMPLETIONS_PATH))
            return str(original_url.copy_with(path=deployment_chat_path, params=query_params))
        v1_root: Final = foundry_v1_root(original_url) or (OPENAI_V1_PATH if resource_base else None)
        if v1_root is not None:
            v1_chat_path: Final = "/" + "/".join((*v1_root, *CHAT_COMPLETIONS_PATH))
            if foundry_project_root(original_url):
                return str(original_url.copy_with(path=v1_chat_path, params=without_api_version(original_url)))
            return str(original_url.copy_with(path=v1_chat_path, params=query_params))

        # Add the path to the base URL
        if "services.ai.azure.com" in api_base:
            new_url = add_path_to_api_base(api_base=api_base, ending_path="/models/chat/completions")
        else:
            new_url = add_path_to_api_base(api_base=api_base, ending_path="/chat/completions")

        # Use the new query_params dictionary
        final_url: Final = httpx.URL(new_url).copy_with(params=query_params)

        return str(final_url)

    def get_required_params(self) -> list[ProviderField]:
        """For a given provider, return it's required fields with a description"""
        return [
            ProviderField(
                field_name="api_key",
                field_type="string",
                field_description="Your Azure AI Studio API Key.",
                field_value="zEJ...",
            ),
            ProviderField(
                field_name="api_base",
                field_type="string",
                field_description="Your Azure AI Studio API Base.",
                field_value="https://Mistral-serverless.",
            ),
        ]

    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        reads_breakpoints: bool | None = None,
        drop_params: bool = False,
        base_model: str | None = None,
    ) -> list[AllMessageValues]:
        """
        - Azure AI Studio doesn't support content as a list. This handles:
            1. Strips message fields that are not part of the OpenAI chat-completions
               schema (thinking_blocks, reasoning_content, provider_specific_fields,
               cache_control).
               Azure AI Foundry backends set additionalProperties=false and reject
               these with "Extra inputs are not permitted", which breaks multi-turn
               Anthropic-format clients that echo thinking blocks back as history.
               Fireworks-hosted FW- models and Foundry's kimi- models accept reasoning_content,
               and Kimi reads its earlier reasoning back from it, so those models keep it.
            2. Transforms list content to a string, except on deployments that read OpenAI explicit
               prompt cache breakpoints (the deployment's own model_info opt-in, else the cost-map entry
               of its base_model or name, as loaded and without a sibling deployment's opt-in): only a
               content part can carry the breakpoint (a message-level one is silently ignored), so those
               keep their text parts, with each Anthropic `cache_control` mark renamed to a breakpoint the
               way the openai provider renames it. Every other part is dropped, exactly as the string
               conversion drops it, before the marks are renamed, so a message-level mark lands on the
               last text part. Under drop_params each breakpoint goes out as `{"mode": "explicit"}`, the only
               shape Foundry takes, and a malformed one is dropped.
            3. If message contains an image, audio, or PDF file part, send as is (user-intended)

        Operates on a deep copy so the caller's messages keep their thinking blocks
        and provider metadata, which a fallback to another provider still needs.
        """
        deployment_reads_breakpoints: Final = (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(model, "azure_ai")
            if reads_breakpoints is None
            else reads_breakpoints
        )
        copied_messages: Final = copy.deepcopy(drop_tool_reference_parts_from_tool_messages(messages))
        stripped_messages: Final = (
            [_with_breakpoints_for_foundry(message, drop_params) for message in copied_messages]
            if deployment_reads_breakpoints
            else copied_messages
        )
        for message in stripped_messages:
            message_dict = cast(dict, message)  # cast-ok: TypedDict is a runtime dict stripped on our copy
            for field in _message_fields_to_strip(model, base_model):
                filter_value_from_dict(message_dict, field)

            if _has_list_only_content_part(message):
                continue

            if deployment_reads_breakpoints and (text_parts := _text_parts(message)):
                message_dict["content"] = list(text_parts)
                continue

            texts = convert_content_list_to_str(message=message)
            if texts:
                message["content"] = texts
        return stripped_messages

    def _is_foundry_model_inference_base(self, api_base: str) -> bool:
        return is_foundry_model_inference_base(api_base)

    def _is_azure_openai_model(self, model: str, api_base: str | None) -> bool:
        if (
            api_base is None
            or self._is_foundry_model_inference_base(api_base)
            or bool(foundry_project_root(httpx.URL(api_base)))
        ):
            return False
        stripped_model: Final = model.split("/", 1)[1] if "/" in model else model
        return (
            stripped_model in litellm.open_ai_chat_completion_models
            or stripped_model in litellm.open_ai_text_completion_models
            or stripped_model in litellm.open_ai_embedding_models
        )

    def _get_openai_compatible_provider_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
        custom_llm_provider: str,
        *,
        chat_has_explicit_entra: bool = False,
    ) -> tuple[str | None, str | None, str]:
        api_base = api_base or get_secret_str("AZURE_AI_API_BASE")
        skip_ambient_key: Final = (
            chat_has_explicit_entra and AzureFoundryModelInfo.get_azure_ai_route(model) != "agents"
        )
        dynamic_api_key: Final = api_key or (None if skip_ambient_key else get_secret_str("AZURE_AI_API_KEY"))

        if self._is_azure_openai_model(model=model, api_base=api_base):
            verbose_logger.debug("Model=%s is Azure OpenAI model. Setting custom_llm_provider='azure'.", model)
            custom_llm_provider = "azure"
        return api_base, dynamic_api_key, custom_llm_provider

    def get_openai_compatible_provider_info(
        self,
        model: str,
        api_base: str | None,
        api_key: str | None,
        custom_llm_provider: str,
        *,
        chat_has_explicit_entra: bool = False,
    ) -> tuple[str | None, str | None, str]:
        return self._get_openai_compatible_provider_info(
            model, api_base, api_key, custom_llm_provider, chat_has_explicit_entra=chat_has_explicit_entra
        )

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        extra_body: Final = optional_params.pop("extra_body", {})
        if extra_body and isinstance(extra_body, dict):
            optional_params.update(extra_body)
        optional_params.pop("max_retries", None)
        deployment_params: Final = _FIELDS.validate_python(litellm_params)
        base_model: Final = deployment_params.get("base_model")
        return {
            "model": model,
            "messages": self._transform_messages(
                messages,
                model,
                _deployment_reads_breakpoints(model, deployment_params),
                bool(litellm_params.get("drop_params") or litellm.drop_params),
                base_model if isinstance(base_model, str) else None,
            ),
            **_without_tool_choice_when_no_tools(optional_params),
        }

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        model_response.model = f"azure_ai/{model}"
        response: Final = super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding if encoding is not None else None,
            api_key=api_key,
            json_mode=json_mode,
        )
        XAIChatConfig.fold_reasoning_tokens_into_completion(response)
        return response

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> "AzureAIChatCompletionResponseIterator":
        return AzureAIChatCompletionResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def should_retry_llm_api_inside_llm_translation_on_http_error(
        self, e: httpx.HTTPStatusError, litellm_params: dict[str, object]
    ) -> bool:
        should_drop_params: Final = litellm_params.get("drop_params") or litellm.drop_params
        error_text: Final = e.response.text

        if "Extra inputs are not permitted" in error_text:
            if should_drop_params or self._error_has_tool_level_extra_fields(error_text):
                return True
        if "unknown field: parameter index is not a valid field" in error_text:
            return True
        if AzureFoundryErrorStrings.SET_EXTRA_PARAMETERS_TO_PASS_THROUGH.value in error_text:
            return True
        return super().should_retry_llm_api_inside_llm_translation_on_http_error(e=e, litellm_params=litellm_params)

    def _error_has_tool_level_extra_fields(self, error_text: str) -> bool:
        return bool(re.search(r"tools\[\d+\]\.", error_text))

    def get_http_error_retry_trigger(self, e: httpx.HTTPStatusError) -> str:
        error_text: Final = e.response.text
        has_tool_extra_fields: Final = self._error_has_tool_level_extra_fields(error_text)
        triggers: Final = tuple(
            name
            for name, matched in (
                ("tool_call_index_strip", "unknown field: parameter index is not a valid field" in error_text),
                (
                    "extra_params_drop",
                    AzureFoundryErrorStrings.SET_EXTRA_PARAMETERS_TO_PASS_THROUGH.value in error_text,
                ),
                ("tool_extra_fields_drop", "Extra inputs are not permitted" in error_text and has_tool_extra_fields),
                (
                    "unprocessable_entity_param_drop",
                    "Extra inputs are not permitted" in error_text and not has_tool_extra_fields,
                ),
            )
            if matched
        )
        return ",".join(triggers) if triggers else super().get_http_error_retry_trigger(e=e)

    @property
    def max_retry_on_unprocessable_entity_error(self) -> int:
        return 2

    def transform_request_on_unprocessable_entity_error(
        self, e: httpx.HTTPStatusError, request_data: dict[str, object]
    ) -> dict[str, object]:
        error_text: Final = e.response.text
        _messages: Final = cast(list[AllMessageValues] | None, request_data.get("messages"))
        if "unknown field: parameter index is not a valid field" in error_text and _messages is not None:
            litellm.remove_index_from_tool_calls(
                messages=_messages,
            )
        elif AzureFoundryErrorStrings.SET_EXTRA_PARAMETERS_TO_PASS_THROUGH.value in error_text:
            request_data = self._drop_extra_params_from_request_data(request_data, error_text)
        if "Extra inputs are not permitted" in error_text and self._error_has_tool_level_extra_fields(error_text):
            request_data = self._drop_tool_level_extra_fields(request_data, error_text)
        data: Final = drop_params_from_unprocessable_entity_error(
            e=e,
            data=request_data,
            model=_request_model(_REQUEST_BODY.validate_python(request_data)),
            drop_params_gated="Extra inputs are not permitted" in error_text
            and not self._error_has_tool_level_extra_fields(error_text),
        )
        return data

    def _drop_tool_level_extra_fields(self, request_data: dict[str, object], error_text: str) -> dict[str, object]:
        fields_to_drop: Final[Collection[str]] = set(re.findall(r"tools\[\d+\]\.([\w-]+)", error_text))
        tools: Final = request_data.get("tools")
        dropped_fields: Final[list[str]] = []  # mutable-ok: local collection of dropped field names
        if fields_to_drop and isinstance(tools, list):
            for tool in tools:
                if isinstance(tool, dict):
                    for field in fields_to_drop:
                        if field in tool:
                            tool.pop(field, None)
                            dropped_fields.append(field)
        if dropped_fields:
            request: Final = _REQUEST_BODY.validate_python(request_data)
            verbose_logger.warning(
                "Dropping tool fields %s for model=%r because Azure AI rejected extra tool inputs.",
                ", ".join(sorted(set(dropped_fields))),
                _request_model(request),
            )
        return request_data

    def _drop_extra_params_from_request_data(
        self, request_data: dict[str, object], error_text: str
    ) -> dict[str, object]:
        params_to_drop: Final = self._extract_params_to_drop_from_error_text(error_text)
        if params_to_drop:
            dropped_params: Final = [param for param in params_to_drop if param in request_data]
            request: Final = _REQUEST_BODY.validate_python(request_data)
            model: Final = _request_model(request)
            warn_dropped_reasoning_params(
                dropped_params,
                request,
                model,
                "Azure AI rejected it as an extra parameter its deployment does not pass through.",
                drop_params_gated=False,
            )
            dropped_non_reasoning: Final = [param for param in dropped_params if param not in REASONING_PARAMS]
            if dropped_non_reasoning:
                verbose_logger.warning(
                    "Dropping %s for model=%r because Azure AI rejected them as extra parameters "
                    "its deployment does not pass through.",
                    ", ".join(dropped_non_reasoning),
                    model,
                )
            for param in dropped_params:
                request_data.pop(param, None)
        return request_data

    def _extract_params_to_drop_from_error_text(self, error_text: str) -> list[str] | None:
        """
        Error text looks like this"
            "Extra parameters ['stream_options', 'extra-parameters'] are not allowed when extra-parameters is not set or set to be 'error'.
        """
        match: Final = re.search(r"\[(.*?)\]", error_text)
        if not match:
            return []

        # Parse the extracted string into a list of parameter names
        params_str: Final = match.group(1)
        params: Final[list[str]] = []
        for param in params_str.split(","):
            # Clean up the parameter name (remove quotes, spaces)
            clean_param = param.strip().strip("'").strip('"')
            if clean_param:
                params.append(clean_param)
        return params
