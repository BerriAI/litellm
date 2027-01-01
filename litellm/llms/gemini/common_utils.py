import base64
import datetime
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, cast

import httpx
from pydantic import JsonValue, TypeAdapter
from typing_extensions import TypedDict as ExtraItemsTypedDict

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.cost.row_configs import with_row_configs
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.url_utils import ensure_api_route, join_api_base
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import CountContextManagement, TokenCountMessagesFormat, TokenCountResponse

# 2.5 Flash has no configurable imageSize and supports ten aspect ratios, excluding these four
# https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/2-5-flash-image
_GEMINI_2_5_FLASH_MODEL_FAMILY: Final = "2.5-flash"
_GEMINI_2_5_FLASH_UNSUPPORTED_ASPECT_RATIOS: Final = frozenset(("1:4", "4:1", "1:8", "8:1"))

# 3.1 Flash supports the 512 tier, while other Gemini image models start at 1K
# https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-1-flash-image
_GEMINI_512_IMAGE_SIZE_MODEL: Final = "gemini-3.1-flash-image"

# Flash Lite supports only 1K, even when the requested dimensions are larger
# https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-1-flash-lite-image
_GEMINI_1K_ONLY_IMAGE_SIZE_MODEL: Final = "gemini-3.1-flash-lite-image"

# LiteLLM chooses the nearest resolution tier using the side length of a square with the same total number of pixels
# as the requested image
_GEMINI_IMAGE_SIZE_1K_THRESHOLD: Final = (512 + 1024) // 2
_GEMINI_IMAGE_SIZE_2K_THRESHOLD: Final = (1024 + 2048) // 2
_GEMINI_IMAGE_SIZE_4K_THRESHOLD: Final = (2048 + 4096) // 2
_GEMINI_IMAGE_SIZE_8K_THRESHOLD: Final = (4096 + 8192) // 2

GEMINI_IMAGE_ASPECT_RATIOS: Final[dict[str, float]] = {
    "1:1": 1 / 1,
    "1:4": 1 / 4,
    "1:8": 1 / 8,
    "2:3": 2 / 3,
    "3:2": 3 / 2,
    "3:4": 3 / 4,
    "4:1": 4 / 1,
    "4:3": 4 / 3,
    "4:5": 4 / 5,
    "5:4": 5 / 4,
    "8:1": 8 / 1,
    "9:16": 9 / 16,
    "16:9": 16 / 9,
    "21:9": 21 / 9,
}

# Supported aspect ratio dimensions from Google Gemini image generation docs:
# https://ai.google.dev/gemini-api/docs/image-generation#aspect_ratios_and_image_size
GEMINI_IMAGE_SIZE_TO_ASPECT_RATIO: Final[dict[tuple[int, int], str]] = {
    (512, 512): "1:1",
    (1024, 1024): "1:1",
    (2048, 2048): "1:1",
    (4096, 4096): "1:1",
    (256, 1024): "1:4",
    (512, 2048): "1:4",
    (1024, 4096): "1:4",
    (2048, 8192): "1:4",
    (192, 1536): "1:8",
    (384, 3072): "1:8",
    (768, 6144): "1:8",
    (1536, 12288): "1:8",
    (424, 632): "2:3",
    (848, 1264): "2:3",
    (1696, 2528): "2:3",
    (3392, 5056): "2:3",
    (632, 424): "3:2",
    (1264, 848): "3:2",
    (2528, 1696): "3:2",
    (5056, 3392): "3:2",
    (448, 600): "3:4",
    (896, 1200): "3:4",
    (1792, 2400): "3:4",
    (3584, 4800): "3:4",
    (1024, 256): "4:1",
    (2048, 512): "4:1",
    (4096, 1024): "4:1",
    (8192, 2048): "4:1",
    (600, 448): "4:3",
    (1200, 896): "4:3",
    (2400, 1792): "4:3",
    (4800, 3584): "4:3",
    (464, 576): "4:5",
    (928, 1152): "4:5",
    (1856, 2304): "4:5",
    (3712, 4608): "4:5",
    (576, 464): "5:4",
    (1152, 928): "5:4",
    (2304, 1856): "5:4",
    (4608, 3712): "5:4",
    (1536, 192): "8:1",
    (3072, 384): "8:1",
    (6144, 768): "8:1",
    (12288, 1536): "8:1",
    (384, 688): "9:16",
    (768, 1376): "9:16",
    (1536, 2752): "9:16",
    (3072, 5504): "9:16",
    (688, 384): "16:9",
    (1376, 768): "16:9",
    (2752, 1536): "16:9",
    (5504, 3072): "16:9",
    (792, 336): "21:9",
    (1584, 672): "21:9",
    (3168, 1344): "21:9",
    (6336, 2688): "21:9",
    (1280, 896): "4:3",
    (896, 1280): "3:4",
}


def map_openai_size_to_gemini_image_config(size: str, model: str, drop_params: bool) -> dict[str, str] | None:
    dimensions: Final = _parse_openai_image_size(size)
    if dimensions is None:
        return None

    width, height = dimensions
    image_config: Final = {"aspectRatio": _map_dimensions_to_gemini_aspect_ratio(width, height, model)}
    image_size: Final = _map_dimensions_to_gemini_image_size(width, height, model, drop_params)
    if supports_gemini_image_size(model):
        image_config["imageSize"] = image_size
    return image_config


def supports_gemini_image_size(model: str) -> bool:
    try:
        model_info: Final = litellm.get_model_info(model=model)
        value: Final = model_info.get("supports_image_size")
        if value is not None:
            return bool(value)
    except Exception:
        pass
    return _GEMINI_2_5_FLASH_MODEL_FAMILY not in model


_JSON_VALUE: Final = TypeAdapter(object)


def _parse_image_config_string(raw_image_config: str, model: str) -> object:
    try:
        return _JSON_VALUE.validate_python(json.loads(raw_image_config))
    except json.JSONDecodeError as exc:
        raise litellm.UnsupportedParamsError(
            model=model,
            message="`imageConfig` must be valid JSON when provided as a string.",
        ) from exc


def map_openai_image_params_to_gemini(
    params: Mapping[str, object],
    model: str,
    supported_params: Sequence[str],
    drop_params: bool,
    optional_params: Mapping[str, object] | None = None,
    parse_image_config_string: bool = False,
) -> dict[str, object]:
    already_mapped: Final[Mapping[str, object]] = optional_params or {}
    filtered_params: Final = {key: value for key, value in params.items() if key in supported_params}

    mapped_params: Final[dict[str, object]] = {}

    if "n" in filtered_params and "n" not in already_mapped:
        mapped_params["sampleCount"] = filtered_params["n"]

    size_param: Final = filtered_params.get("size")
    if isinstance(size_param, str) and "size" not in already_mapped:
        image_config: Final = map_openai_size_to_gemini_image_config(
            size_param,
            model,
            drop_params,
        )
        if image_config is not None:
            mapped_params["imageConfig"] = image_config

    raw_image_config: Final = filtered_params.get("imageConfig")
    image_config_param: Final[object] = (
        _parse_image_config_string(raw_image_config, model)
        if isinstance(raw_image_config, str) and parse_image_config_string
        else raw_image_config
    )
    if isinstance(image_config_param, dict):
        mapped_params["imageConfig"] = image_config_param

    for key, value in filtered_params.items():
        if key not in ("n", "size", "imageConfig", "tools", "web_search_options") and key not in already_mapped:
            mapped_params[key] = value

    return mapped_params


def _dedupe_gemini_search_tools(tools: list[dict[str, object]]) -> list[dict[str, object]]:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    search_tool_keys: Final = VertexGeminiConfig.search_tool_keys()
    seen_search_keys: Final[set[str]] = set()
    deduped_tools: Final[list[dict[str, object]]] = []

    for tool in tools:
        if not isinstance(tool, dict):
            deduped_tools.append(tool)
            continue

        search_key = next((key for key in search_tool_keys if key in tool), None)
        if search_key is None:
            deduped_tools.append(tool)
            continue

        if search_key in seen_search_keys:
            continue

        seen_search_keys.add(search_key)
        deduped_tools.append(tool)

    return deduped_tools


def _has_gemini_search_tool(tools: list[object]) -> bool:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    search_tool_keys: Final = VertexGeminiConfig.search_tool_keys()
    return any(isinstance(tool, dict) and any(key in tool for key in search_tool_keys) for tool in tools)


def map_gemini_image_tools_params(
    non_default_params: Mapping[str, object],
    mapped_params: Mapping[str, object],
) -> dict[str, object]:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    gemini_config: Final = VertexGeminiConfig()
    result = dict(mapped_params)
    result.pop("web_search_options", None)

    tools_value: Final = non_default_params.get("tools")
    if isinstance(tools_value, list) and tools_value:
        mapped_tools: Final = gemini_config.map_function(value=tools_value, optional_params=result)
        result = gemini_config.add_tools_to_optional_params(result, mapped_tools)

    web_search_options: Final = non_default_params.get("web_search_options")
    existing_tools: Final = result.get("tools")
    if isinstance(web_search_options, dict) and not (
        isinstance(existing_tools, list) and _has_gemini_search_tool(existing_tools)
    ):
        search_tool: Final = gemini_config.map_web_search_options(web_search_options)
        result = gemini_config.add_tools_to_optional_params(result, [search_tool])

    gemini_config.drop_search_tools_mixed_with_functions(result)

    resolved_tools: Final = result.get("tools")
    if isinstance(resolved_tools, list):
        result["tools"] = _dedupe_gemini_search_tools(resolved_tools)

    return result


def get_gemini_image_web_search_requests(
    response_data: Mapping[str, object],
) -> int | None:
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    raw_candidates: Final = response_data.get("candidates")
    candidates: Final[list[object]] = raw_candidates if isinstance(raw_candidates, list) else []
    grounding_metadata: Final[list[dict[str, object]]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        candidate_grounding = candidate.get("groundingMetadata")
        if isinstance(candidate_grounding, list):
            grounding_metadata.extend(candidate_grounding)
        elif isinstance(candidate_grounding, dict):
            grounding_metadata.append(candidate_grounding)

    return VertexGeminiConfig.calculate_web_search_requests(grounding_metadata)


def get_gemini_image_generation_config(
    model: str,
    optional_params: Mapping[str, object],
) -> dict[str, object]:
    generation_config: Final[dict[str, object]] = {"response_modalities": ["IMAGE", "TEXT"]}

    raw_image_config: Final = optional_params.get("imageConfig")
    image_config: Final[dict[str, object]] = {}
    if isinstance(raw_image_config, dict):
        image_config.update(raw_image_config)

    if not supports_gemini_image_size(model):
        image_config.pop("imageSize", None)

    if image_config:
        generation_config["imageConfig"] = image_config

    candidate_count: Final = next(
        (optional_params[key] for key in ("candidateCount", "candidate_count") if optional_params.get(key) is not None),
        None,
    )
    if candidate_count is not None:
        generation_config["candidateCount"] = candidate_count

    return generation_config


def _parse_openai_image_size(size: str) -> tuple[int, int] | None:
    if size == "auto":
        return None

    width_str, separator, height_str = size.lower().partition("x")
    if not separator:
        return None

    try:
        width: Final = int(width_str)
        height: Final = int(height_str)
    except ValueError:
        return None

    if width <= 0 or height <= 0:
        return None

    return width, height


def _map_dimensions_to_gemini_aspect_ratio(width: int, height: int, model: str) -> str:
    aspect_ratios: Final = tuple(
        ratio
        for ratio in GEMINI_IMAGE_ASPECT_RATIOS
        if _GEMINI_2_5_FLASH_MODEL_FAMILY not in model or ratio not in _GEMINI_2_5_FLASH_UNSUPPORTED_ASPECT_RATIOS
    )
    known_ratio: Final = GEMINI_IMAGE_SIZE_TO_ASPECT_RATIO.get((width, height))
    if known_ratio is not None and known_ratio in aspect_ratios:
        return known_ratio

    requested_ratio: Final = width / height
    return min(
        aspect_ratios,
        key=lambda aspect_ratio: abs(math.log(GEMINI_IMAGE_ASPECT_RATIOS[aspect_ratio] / requested_ratio)),
    )


def _map_dimensions_to_gemini_image_size(width: int, height: int, model: str, drop_params: bool) -> str:
    if _GEMINI_1K_ONLY_IMAGE_SIZE_MODEL in model:
        return "1K"

    effective_square_side: Final = math.sqrt(width * height)
    if effective_square_side < _GEMINI_IMAGE_SIZE_1K_THRESHOLD:
        if _GEMINI_512_IMAGE_SIZE_MODEL not in model:
            return "1K"
        else:
            return "512"
    if effective_square_side < _GEMINI_IMAGE_SIZE_2K_THRESHOLD:
        return "1K"
    if effective_square_side < _GEMINI_IMAGE_SIZE_4K_THRESHOLD:
        return "2K"
    if effective_square_side < _GEMINI_IMAGE_SIZE_8K_THRESHOLD or (
        drop_params and _gemini_max_image_size(model) != "8K"
    ):
        return "4K"
    return "8K"


def _registered_fields(row: Mapping[str, object]) -> frozenset[str]:
    return row.registered_fields if isinstance(row, model_cost_table.AliasedCostEntry) else frozenset()


def _gemini_max_image_size(model: str) -> object:
    name: Final = model.rsplit("/", 1)[-1]
    catalog: Final = cast(  # cast-ok: the published catalog contains model rows
        Mapping[str, Mapping[str, object]], model_cost_table.published()
    )
    return next(
        (
            size
            for candidate in (model, f"gemini/{name}", f"vertex_ai/{name}", name)
            if (row := catalog.get(candidate)) is not None
            and (size := with_row_configs(row, registered=_registered_fields(row)).get("gemini_max_image_size"))
            is not None
        ),
        None,
    )


class GeminiError(BaseLLMException):
    pass


class GeminiModelInfo(BaseLLMModelInfo):
    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        """Google AI Studio sends api key via x-goog-api-key header"""
        return headers

    @property
    def api_version(self) -> str:
        return "v1beta"

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        return api_base or get_secret_str("GEMINI_API_BASE") or "https://generativelanguage.googleapis.com"

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or (get_secret_str("GOOGLE_API_KEY")) or (get_secret_str("GEMINI_API_KEY"))

    @staticmethod
    def get_base_model(model: str) -> str | None:
        return model.replace("gemini/", "")

    def process_model_name(self, models: Iterable[Mapping[str, str]]) -> list[str]:
        litellm_model_names: Final[list[str]] = []
        for model in models:
            stripped_model_name = model["name"].replace("models/", "")
            litellm_model_name = "gemini/" + stripped_model_name
            litellm_model_names.append(litellm_model_name)
        return litellm_model_names

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        api_base = GeminiModelInfo.get_api_base(api_base)
        api_key = GeminiModelInfo.get_api_key(api_key)
        if api_key is None:
            raise ValueError(
                "GEMINI_API_BASE or GEMINI_API_KEY/GOOGLE_API_KEY is not set. Please set the environment variable, to query Gemini's `/models` endpoint."
            )

        response: Final = litellm.module_level_client.get(
            url=join_api_base(ensure_api_route(api_base, self.api_version), "models"),
            headers={"x-goog-api-key": api_key},
        )

        if response.status_code != 200:
            raise ValueError(
                f"Failed to fetch models from Gemini. Status code: {response.status_code}, Response: {response.json()}"
            )

        listing: Final = cast(  # cast-ok: the body passes through unvalidated, as before it was typed
            Mapping[str, Iterable[Mapping[str, str]]], _JSON_VALUE.validate_python(response.json())
        )

        litellm_model_names: Final = self.process_model_name(listing["models"])
        return litellm_model_names

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return GeminiError(status_code=status_code, message=error_message, headers=headers)

    def get_token_counter(self) -> BaseTokenCounter | None:
        """
        Factory method to create a token counter for this provider.

        Returns:
            Optional TokenCounterInterface implementation for this provider,
            or None if token counting is not supported.
        """
        return GoogleAIStudioTokenCounter()


def encode_unserializable_types(data: dict[str, object], depth: int = 0) -> dict[str, object]:
    """Converts unserializable types in dict to json.dumps() compatible types.

    This function is called in models.py after calling convert_to_dict(). The
    convert_to_dict() can convert pydantic object to dict. However, the input to
    convert_to_dict() is dict mixed of pydantic object and nested dict(the output
    of converters). So they may be bytes in the dict and they are out of
    `ser_json_bytes` control in model_dump(mode='json') called in
    `convert_to_dict`, as well as datetime deserialization in Pydantic json mode.

    Returns:
      A dictionary with json.dumps() incompatible type (e.g. bytes datetime)
      to compatible type (e.g. base64 encoded string, isoformat date string).
    """
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        return data
    processed_data: Final[dict[str, object]] = {}
    if not isinstance(data, dict):
        return data
    for key, value in data.items():
        if isinstance(value, bytes):
            processed_data[key] = base64.urlsafe_b64encode(value).decode("ascii")
        elif isinstance(value, datetime.datetime):
            processed_data[key] = value.isoformat()
        elif isinstance(value, dict):
            processed_data[key] = encode_unserializable_types(value, depth + 1)
        elif isinstance(value, list):
            if all(isinstance(v, bytes) for v in value):
                processed_data[key] = [base64.urlsafe_b64encode(v).decode("ascii") for v in value]
            if all(isinstance(v, datetime.datetime) for v in value):
                processed_data[key] = [v.isoformat() for v in value]
            else:
                processed_data[key] = [encode_unserializable_types(v, depth + 1) for v in value]
        else:
            processed_data[key] = value
    return processed_data


def get_api_key_from_env() -> str | None:
    return get_secret_str("GOOGLE_API_KEY") or get_secret_str("GEMINI_API_KEY")


_COUNT_TOKENS_REQUEST_FIELDS: Final = frozenset({"model", "contents", "system_instruction", "tools"})


class _ForwardedLitellmParams(ExtraItemsTypedDict, total=False, extra_items=object):
    pass


class GoogleAIStudioTokenCounter(BaseTokenCounter):
    """Token counter implementation for Google AI Studio provider."""

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        from litellm.types.utils import LlmProviders

        return custom_llm_provider == LlmProviders.GEMINI.value

    async def count_tokens(
        self,
        model_to_use: str,
        messages: list[dict[str, object]] | None,
        contents: list[dict[str, object]] | None,
        deployment: dict[str, object] | None = None,
        request_model: str = "",
        tools: list[dict[str, object]] | None = None,
        system: object | None = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: CountContextManagement | None = None,
        chat_params: Mapping[str, JsonValue] = MappingProxyType({}),
        count_options: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> TokenCountResponse | None:
        import copy

        from litellm.litellm_core_utils.core_helpers import decoded_json_object
        from litellm.llms.anthropic.messages.context_management.inference_view import (
            InferenceRequestViewError,
            count_context_edits,
            inference_request_view,
        )
        from litellm.llms.gemini.count_tokens.handler import GoogleAIStudioTokenCounter
        from litellm.llms.vertex_ai.count_tokens.context import (
            VertexGeminiCountContextError,
            count_context_error_response,
            gemini_count_call_params,
            gemini_count_contents,
            malformed_messages_error,
            provider_error_response,
            unconvertible_messages_error,
            vertex_gemini_count_context,
        )

        litellm_params: Final = decoded_json_object((deployment or {}).get("litellm_params", {}))
        request_view: Final = await inference_request_view(
            messages or [],
            system,
            messages_format,
            count_context_edits(context_management, tools, litellm_params, model_to_use),
        )
        if isinstance(request_view, InferenceRequestViewError):
            return count_context_error_response(request_view, request_model, model_to_use)
        count_context: Final = vertex_gemini_count_context(
            system=request_view.system,
            tools=tools,
            model=model_to_use,
            custom_llm_provider="gemini",
            chat_params=gemini_count_call_params(messages_format, chat_params, count_options, output_format),
            extra_body=litellm_params.get("extra_body"),
        )
        if isinstance(count_context, VertexGeminiCountContextError):
            return count_context_error_response(count_context, request_model, model_to_use)
        blocks_error: Final = unconvertible_messages_error(
            request_view.messages, messages_format
        ) or malformed_messages_error(messages, messages_format, deployment)
        if blocks_error is not None:
            return count_context_error_response(blocks_error, request_model, model_to_use)

        count_tokens_params_request: Final = copy.deepcopy(litellm_params)
        resolved_contents: Final = (
            contents
            if contents is not None
            else await gemini_count_contents(
                request_view.messages, messages_format, model_to_use, "gemini", count_tokens_params_request
            )
        )
        if isinstance(resolved_contents, VertexGeminiCountContextError):
            return count_context_error_response(resolved_contents, request_model, model_to_use)
        try:
            result: Final = await GoogleAIStudioTokenCounter().acount_tokens(
                **_ForwardedLitellmParams(
                    **{k: v for k, v in count_tokens_params_request.items() if k not in _COUNT_TOKENS_REQUEST_FIELDS}
                ),
                model=model_to_use,
                contents=resolved_contents,
                system_instruction=count_context.system_instruction,
                tools=count_context.tools,
            )
        except litellm.APIError as error:
            return provider_error_response(error, request_model, model_to_use)

        if result is not None:
            return TokenCountResponse.model_validate(
                {
                    "total_tokens": result.get("totalTokens", 0),
                    "request_model": request_model,
                    "model_used": model_to_use,
                    "tokenizer_type": result.get("tokenizer_used", ""),
                    "original_response": result,
                }
            )

        return None
