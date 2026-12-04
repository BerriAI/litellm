import copy
import enum
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast
from urllib.parse import quote

import httpx
from httpx import Response
from typing_extensions import assert_never

import litellm
from litellm._logging import verbose_logger
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    audio_or_image_in_message_content,
    convert_content_list_to_str,
    filter_value_from_dict,
    tool_reference_parts_as_text_in_tool_messages,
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
from litellm.llms.openai.chat.gpt_5_transformation import OpenAIGPT5Config
from litellm.llms.openai.common_utils import drop_params_from_unprocessable_entity_error
from litellm.llms.openai.openai import OpenAIConfig
from litellm.llms.xai.chat.transformation import XAIChatConfig
from litellm.router_utils.reasoning_effort_capability import (
    REASONING_EFFORT_ADVERTISEMENT_ORDER,
    declared_reasoning_efforts,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ModelResponse, ProviderField
from litellm.utils import (
    add_path_to_api_base,
    catalog_row_with_runtime_registrations,
    has_catalog_entry,
    supports_tool_choice,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


def _is_plain_path_segment(segment: str) -> bool:
    return quote(segment, safe="") == segment and segment.strip(".") != ""


class AzureFoundryErrorStrings(str, enum.Enum):
    SET_EXTRA_PARAMETERS_TO_PASS_THROUGH = "Set extra-parameters to 'pass-through'"


NON_OPENAI_SPEC_MESSAGE_FIELDS: Final = (
    "thinking_blocks",
    "reasoning_content",
    "provider_specific_fields",
    "cache_control",
)


_LEVELS_LEFT_TO_THE_MODEL: Final = frozenset(("default", "auto"))
_REASONING_CONTENT_MODEL_PREFIXES: Final = (AZURE_FOUNDRY_FIREWORKS_MODEL_ID_PREFIX.casefold(), "kimi-")


def _capability_models(model: str, base_model: str | None) -> tuple[str, ...]:
    return tuple(name.removeprefix("azure_ai/") for name in (model, base_model) if name)


def _message_fields_to_strip(model: str, base_model: str | None) -> tuple[str, ...]:
    names: Final = _capability_models(model, base_model)
    if not any(name.casefold().startswith(_REASONING_CONTENT_MODEL_PREFIXES) for name in names):
        return NON_OPENAI_SPEC_MESSAGE_FIELDS
    return tuple(field for field in NON_OPENAI_SPEC_MESSAGE_FIELDS if field != "reasoning_content")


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


def _catalog_row(key: str) -> Mapping[str, object] | None:
    canonical: Final = GetModelCostMap.loaded_model_cost_map_key(key)
    catalog_row: Final = catalog_row_with_runtime_registrations(canonical) if canonical is not None else None
    registered_row: Final = catalog_row_with_runtime_registrations(key)
    if catalog_row is None or registered_row is None:
        return registered_row if catalog_row is None else catalog_row
    return {**catalog_row, **registered_row}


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
    catalog_levels: Final = _catalog_reasoning_efforts(model, base_model)
    if catalog_levels is None:
        return {}
    requested: Final = non_default_params[_REASONING_EFFORT]
    outcome: Final = _foundry_reasoning_effort(requested, None if level_check_waived else catalog_levels)
    match outcome:
        case _SendReasoningEffort(level=level, dropped_fields=dropped_fields):
            if dropped_fields:
                verbose_logger.warning(
                    "Dropping %s=%r for model=%r because Azure AI Foundry takes only a level name, so only %r is sent.",
                    _REASONING_EFFORT,
                    dropped_fields,
                    model,
                    level,
                )
            return {_REASONING_EFFORT: level}
        case _LeaveReasoningEffortToModel():
            non_default_params.pop(_REASONING_EFFORT)
            return {}
        case _UnsendableReasoningEffort(reason=reason) if drop_params:
            verbose_logger.warning(
                "Dropping %s=%r for model=%r (drop_params=True) because %s", _REASONING_EFFORT, requested, model, reason
            )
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


class AzureAIStudioConfig(OpenAIConfig):
    @staticmethod
    def gpt_5_base_model(model: str, base_model: str | None) -> str | None:
        """The deployment name a gpt-5-family base_model stands for, so a custom-named deployment takes the
        params and request shape of the deployment named after its base_model. A deployment named after a
        model LiteLLM knows keeps its own name, since its base_model then only sets pricing."""
        if base_model is None or azureAIGPT5Config.is_model_gpt_5_model(model) or has_catalog_entry(model, "azure_ai"):
            return None
        name: Final = base_model.rsplit("/", 1)[-1]
        return name if azureAIGPT5Config.is_model_gpt_5_model(name) else None

    def get_supported_openai_params(self, model: str) -> list[str]:
        model_supports_tool_choice = True  # azure ai supports this by default
        if not supports_tool_choice(model=f"azure_ai/{model}"):
            model_supports_tool_choice = False
        supported_params = (
            azureAIGPT5Config.get_supported_openai_params(model)
            if azureAIGPT5Config.is_model_gpt_5_model(model)
            else _with_reasoning_effort(super().get_supported_openai_params(model), model)
        )
        if not model_supports_tool_choice:
            supported_params = [param for param in supported_params if param != "tool_choice"]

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
            )
        foundry_effort: Final = _reasoning_effort_params(
            non_default_params,
            model,
            base_model=base_model,
            level_check_waived=_REASONING_EFFORT in allowed_openai_params,
            drop_params=drop_params or litellm.drop_params is True,
        )
        return {
            **super().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=drop_params,
                declared_reasoning_efforts=declared_reasoning_efforts,
                allowed_openai_params=allowed_openai_params,
            ),
            **foundry_effort,
        }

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
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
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
            headers = BaseAzureLLM.base_validate_azure_environment(headers=headers, litellm_params=litellm_params_obj)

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
        optional_params: dict,
        litellm_params: dict,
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
        base_model: str | None = None,
    ) -> list:
        """
        - Azure AI Studio doesn't support content as a list. This handles:
            1. Strips message fields that are not part of the OpenAI chat-completions
               schema (thinking_blocks, reasoning_content, provider_specific_fields,
               cache_control).
               Azure AI Foundry backends set additionalProperties=false and reject
               these with "Extra inputs are not permitted", which breaks multi-turn
               Anthropic-format clients that echo thinking blocks back as history.
               Fireworks-hosted FW- models, named directly or through base_model, accept
               reasoning_content and Kimi reads its earlier reasoning back from it, so
               those models keep it.
            2. Transforms list content to a string.
            3. If message contains an image or audio, send as is (user-intended)

        Operates on a deep copy so the caller's messages keep their thinking blocks
        and provider metadata, which a fallback to another provider still needs.
        """
        copied_messages: Final = copy.deepcopy(messages)
        stripped_messages: Final = tool_reference_parts_as_text_in_tool_messages(copied_messages)
        for unrendered_message, message in zip(copied_messages, stripped_messages, strict=True):
            message_dict = cast(dict, message)  # cast-ok: TypedDict is a runtime dict stripped on our copy
            for field in _message_fields_to_strip(model, base_model):
                filter_value_from_dict(message_dict, field)

            # Do nothing if the message contains an image or audio
            if audio_or_image_in_message_content(message):
                continue

            texts = convert_content_list_to_str(message=unrendered_message)
            if texts:
                message["content"] = texts
        return stripped_messages

    def _is_foundry_model_inference_base(self, api_base: str) -> bool:
        return is_foundry_model_inference_base(api_base)

    def _is_azure_openai_model(self, model: str, api_base: str | None) -> bool:
        if api_base is None or self._is_foundry_model_inference_base(api_base):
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
    ) -> tuple[str | None, str | None, str]:
        api_base = api_base or get_secret_str("AZURE_AI_API_BASE")
        dynamic_api_key: Final = api_key or get_secret_str("AZURE_AI_API_KEY")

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
    ) -> tuple[str | None, str | None, str]:
        return self._get_openai_compatible_provider_info(model, api_base, api_key, custom_llm_provider)

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        extra_body: Final = optional_params.pop("extra_body", {})
        if extra_body and isinstance(extra_body, dict):
            optional_params.update(extra_body)
        optional_params.pop("max_retries", None)
        deployment_params: Final = as_str_mapping(litellm_params)
        base_model: Final = deployment_params.get("base_model") if deployment_params is not None else None
        return {
            "model": model,
            "messages": self._transform_messages(messages, model, base_model if isinstance(base_model, str) else None),
            **optional_params,
        }

    def transform_response(
        self,
        model: str,
        raw_response: Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        model_response.model = f"azure_ai/{model}"
        return super().transform_response(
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

    def should_retry_llm_api_inside_llm_translation_on_http_error(
        self, e: httpx.HTTPStatusError, litellm_params: dict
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

    @property
    def max_retry_on_unprocessable_entity_error(self) -> int:
        return 2

    def transform_request_on_unprocessable_entity_error(self, e: httpx.HTTPStatusError, request_data: dict) -> dict:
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
        data: Final = drop_params_from_unprocessable_entity_error(e=e, data=request_data)
        return data

    def _drop_tool_level_extra_fields(self, request_data: dict, error_text: str) -> dict:
        fields_to_drop: Final = set(re.findall(r"tools\[\d+\]\.([\w-]+)", error_text))
        tools: Final = request_data.get("tools")
        if fields_to_drop and isinstance(tools, list):
            for tool in tools:
                if isinstance(tool, dict):
                    for field in fields_to_drop:
                        tool.pop(field, None)
        return request_data

    def _drop_extra_params_from_request_data(self, request_data: dict, error_text: str) -> dict:
        params_to_drop: Final = self._extract_params_to_drop_from_error_text(error_text)
        if params_to_drop:
            for param in params_to_drop:
                if param in request_data:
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
        params: Final = []
        for param in params_str.split(","):
            # Clean up the parameter name (remove quotes, spaces)
            clean_param = param.strip().strip("'").strip('"')
            if clean_param:
                params.append(clean_param)
        return params
