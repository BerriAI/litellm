import asyncio
import json
import math
import re
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache, partial
from itertools import accumulate, chain, groupby, islice, starmap, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, NoReturn, TypeAlias, TypeVar, cast, get_args, get_type_hints
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.cost.row_configs import with_row_configs
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.fallback_generalizations import match_fill_missing_generalizations
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    DEFS_MAX_INLINED_BYTES,
    DefsInliningBudgetExceededError,
    defs_expand_past,
    defs_with_alias_chains_shortened,
    estimate_json_structure_bytes,
    estimate_sent_json_bytes,
    inlined_defs_bytes_at_least,
    root_defs_of,
    unpack_defs,
)
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.gemini.common_utils import (
    GEMINI_IMAGE_ASPECT_RATIOS,
    GEMINI_IMAGE_SIZE_TO_ASPECT_RATIO,
    map_openai_size_to_gemini_image_config,
)
from litellm.llms.vertex_ai.request_labels import (
    VERTEX_REQUEST_LABELS_MAX,
    resolve_vertex_request_labels,
    string_labels,
    vertex_metadata_sources,
    vertex_request_label_fields,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.vertex_ai import (
    VERTEX_AI_PROVIDER_METADATA_FIELDS,
    PartType,
    Schema,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CountContextManagement, TokenCountMessagesFormat, TokenCountResponse
from litellm.utils import (
    is_gemini_tts_model,
    remove_additional_properties,
    remove_strict_from_schema,
    supports_response_schema,
    supports_system_messages,
)

if TYPE_CHECKING:
    from litellm.llms.anthropic.count_tokens.transformation import AnthropicCountFields

GEMINI_VIDEO_METADATA_KEYS: Final = MappingProxyType(
    {"fps": "fps", "start_offset": "startOffset", "end_offset": "endOffset", "content_layers": "contentLayers"}
)


GEMINI_FILES_API_URI_PREFIX: Final = "https://generativelanguage.googleapis.com/v1beta/files/"
GEMINI_FILES_API_V1_URI_PREFIX: Final = "https://generativelanguage.googleapis.com/v1/files/"
GEMINI_FILES_API_URI_PREFIXES: Final = (
    GEMINI_FILES_API_URI_PREFIX,
    GEMINI_FILES_API_V1_URI_PREFIX,
)


def _is_served_under_an_alias(row: Mapping[str, object], name: str, key: str) -> bool:
    return (
        key in get_args(GeminiRowFlag)
        and isinstance(row, AliasedCostEntry)
        and bool(row.names)
        and name != row.names[0]
        and key not in row.registered_fields
    )


def _gemini_catalog_rows(model: str, custom_llm_provider: str | None) -> tuple[tuple[str, Mapping[str, object]], ...]:
    name: Final = model.rsplit("/", 1)[-1]
    catalog: Final = cast(  # cast-ok: the published catalog contains model rows
        Mapping[str, Mapping[str, object]], model_cost_table.published()
    )
    candidates: Final = (
        (model, f"gemini/{name}", f"vertex_ai/{name}", name)
        if custom_llm_provider is None
        else (f"{custom_llm_provider}/{name}", name)
    )
    return tuple((candidate, catalog[candidate]) for candidate in candidates if candidate in catalog)


def _gemini_catalog_flag(model: str, key: str, custom_llm_provider: str | None) -> bool | None:
    flags: Final = tuple(
        flag
        for flag in (
            row.get(key)
            for candidate, row in _gemini_catalog_rows(model, custom_llm_provider)
            if not _is_served_under_an_alias(row, candidate, key)
        )
        if isinstance(flag, bool)
    )
    if flags:
        return flags[0]
    defaults: Final = match_fill_missing_generalizations(
        f"gemini/{model.rsplit('/', 1)[-1]}", custom_llm_provider or "gemini"
    )
    default_flag: Final = defaults.get(key) if defaults is not None else None
    return default_flag if isinstance(default_flag, bool) else None


def gemini_media_capability(
    model: str,
    key: Literal["supports_part_media_resolution", "supports_media_in_tool_response"],
    *,
    custom_llm_provider: str | None = None,
) -> bool:
    flag: Final = _gemini_catalog_flag(model, key, custom_llm_provider)
    if flag is not None:
        return flag

    from .gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    # Older cost maps lack these flags, including for models no longer listed in the catalog.
    return VertexGeminiConfig.is_gemini_3_or_newer(model)


def gemini_takes_media_resolution(model: str, custom_llm_provider: str | None) -> bool:
    return _gemini_catalog_flag(model, "gemini_supports_media_resolution", custom_llm_provider) is not False


def gemini_sizes_original_images(model: str, custom_llm_provider: str | None) -> bool:
    flag: Final = _gemini_catalog_flag(model, "gemini_supports_media_resolution", custom_llm_provider)
    if flag is not None:
        return flag
    rows: Final = _gemini_catalog_rows(model, custom_llm_provider)
    return not rows or rows[0][1].get("mode") != "image_generation"


def gemini_supports_global_media_resolution(model: str, custom_llm_provider: str | None) -> bool:
    if not gemini_takes_media_resolution(model, custom_llm_provider):
        return False
    flag: Final = _gemini_catalog_flag(model, "gemini_supports_global_media_resolution", custom_llm_provider)
    return "gemini-2" in model if flag is None else flag


def gemini_supports_part_media_resolution(model: str, custom_llm_provider: str | None) -> bool:
    return gemini_takes_media_resolution(model, custom_llm_provider) and gemini_media_capability(
        model, "supports_part_media_resolution", custom_llm_provider=custom_llm_provider
    )


def gemini_rejects_part_media_resolution(model: str, custom_llm_provider: str | None) -> bool:
    if not gemini_takes_media_resolution(model, custom_llm_provider):
        return True
    return _gemini_catalog_flag(
        model, "supports_part_media_resolution", custom_llm_provider
    ) is False and not gemini_supports_global_media_resolution(model, custom_llm_provider)


GeminiRowFlag: TypeAlias = Literal[
    "gemini_supports_function_call_id",
    "gemini_supports_penalty_parameters",
    "gemini_uses_thinking_level",
    "gemini_supports_integer_enums",
    "gemini_requires_thought_signature",
    "gemini_uses_v1alpha_api",
    "gemini_supports_response_json_schema",
]


def _name_takes_response_json_schema(model: str) -> bool:
    model_lower: Final = model.lower()
    return "gemini-" in model_lower and re.search(r"gemini-(?:1(?:\.\d+)?|exp|pro|flash)(?:-|$)", model_lower) is None


def gemini_row_flag(model: str, key: GeminiRowFlag, *, custom_llm_provider: str | None = None) -> bool:
    # A route that wraps the Google AI Studio API, like opencode_go, reads the same rows AI Studio does.
    provider: Final = (
        custom_llm_provider
        if custom_llm_provider in (None, "gemini", "vertex_ai")
        else "vertex_ai"
        if custom_llm_provider == "vertex_ai_beta"
        else "gemini"
    )
    flag: Final = _gemini_catalog_flag(model, key, provider)
    if flag is not None:
        return flag
    if key == "gemini_supports_response_json_schema":
        return _name_takes_response_json_schema(model)

    from .gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    # Rows without the flag, and models not in the cost map, keep the behavior their name implies.
    is_gemini_3_or_newer: Final = VertexGeminiConfig.is_gemini_3_or_newer(model)
    return not is_gemini_3_or_newer if key == "gemini_supports_penalty_parameters" else is_gemini_3_or_newer


def vertex_ai_keeps_speaker_labels_with_custom_vocabulary(model: str) -> bool:
    """Whether the model's cost map row says Vertex returns speaker labels once customVocabulary is set."""
    name: Final = model.rsplit("/", 1)[-1]
    catalog: Final = cast(  # cast-ok: the published catalog contains model rows
        Mapping[str, Mapping[str, object]], model_cost_table.published()
    )
    return any(
        with_row_configs(
            row, registered=row.registered_fields if isinstance(row, AliasedCostEntry) else frozenset()
        ).get("vertex_ai_supports_speaker_labels_with_custom_vocabulary")
        is True
        for row in (catalog.get(candidate, {}) for candidate in (f"vertex_ai/{name}", name))
    )


def gemini_takes_speech_metadata(model: str, custom_llm_provider: str | None, drop_params: bool) -> bool:
    flag: Final = _gemini_catalog_flag(model, "supports_speech_metadata", custom_llm_provider)
    return is_gemini_tts_model(model) and not drop_params if flag is None else flag


@dataclass(frozen=True, slots=True)
class SpeechMetadataRejected:
    message: str


def raise_speech_metadata_rejected(
    rejection: SpeechMetadataRejected, model: str | None, custom_llm_provider: str | None
) -> NoReturn:
    raise UnsupportedParamsError(message=rejection.message, model=model, llm_provider=custom_llm_provider)


def gemini_creates_explicit_context_caches(model: str, custom_llm_provider: str) -> bool:
    return _gemini_catalog_flag(model, "supports_explicit_context_caching", custom_llm_provider) is not False


_YOUTUBE_VIDEO_URL: Final = re.compile(
    r"(?i:https?://(?:(?:www|m)\.)?youtube\.com(?::443)?/)(?:watch\?(?:[^#]*&)?v=|shorts/|embed/)[\w-]"
    r"|(?i:https?://youtu\.be(?::443)?/)[\w-]"
)


def gemini_fetches_url_itself(url: str) -> bool:
    return url.startswith(GEMINI_FILES_API_URI_PREFIXES) or _YOUTUBE_VIDEO_URL.match(url) is not None


def youtube_video_mime_type(url: str) -> str | None:
    return "video/mp4" if _YOUTUBE_VIDEO_URL.match(url) else None


def normalize_youtube_url(url: str) -> str:
    if _YOUTUBE_VIDEO_URL.match(url) is None:
        return url
    parts: Final = urlsplit(url)
    return urlunsplit(parts._replace(scheme=parts.scheme.lower(), netloc=parts.hostname or parts.netloc))


def map_vertex_image_size(size: object, model: str, drop_params: bool) -> Mapping[str, str] | None:
    if (
        not isinstance(size, str)
        or (image_config := map_openai_size_to_gemini_image_config(size, model, drop_params)) is None
    ):
        return None

    width, height = map(int, size.lower().split("x"))
    requested_ratio: Final = width / height
    aspect_ratio: Final = image_config["aspectRatio"]
    if (
        not math.isclose(GEMINI_IMAGE_ASPECT_RATIOS[aspect_ratio], requested_ratio)
        and GEMINI_IMAGE_SIZE_TO_ASPECT_RATIO.get((width, height)) != aspect_ratio
    ):
        verbose_logger.warning("Vertex AI size %s is approximated with aspectRatio %s", size, aspect_ratio)
    return MappingProxyType(image_config)


def gemini_video_metadata_from_openai(video_metadata: Mapping[str, object]) -> Mapping[str, object]:
    return {
        gemini_key: video_metadata[openai_key]
        for openai_key, gemini_key in GEMINI_VIDEO_METADATA_KEYS.items()
        if openai_key in video_metadata
    }


VERTEX_SELF_DEPLOYED_ENDPOINT_UNSUPPORTED_PARAMS: Final = frozenset(
    {
        "audio",
        "max_retries",
        "modalities",
        "prediction",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
        "store",
        "web_search_options",
    }
)


class VertexAILyriaModelInfo(TypedDict):
    vertex_ai_audio_api: ReadOnly[Literal["lyria_predict", "lyria_interactions"]]
    supported_audio_formats: ReadOnly[tuple[Literal["mp3", "wav"], ...]]
    output_cost_per_image: NotRequired[ReadOnly[float]]


_VERTEX_AI_LYRIA_MODEL_INFO_ADAPTER: Final = TypeAdapter(VertexAILyriaModelInfo)
_JSON_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])


def _validate_vertex_ai_lyria_model_info(raw_model_info: object) -> VertexAILyriaModelInfo | None:
    if raw_model_info is None:
        return None
    try:
        return _VERTEX_AI_LYRIA_MODEL_INFO_ADAPTER.validate_python(raw_model_info)
    except ValidationError:
        return None


@lru_cache(maxsize=1)
def _bundled_vertex_ai_lyria_model_infos() -> Mapping[str, VertexAILyriaModelInfo]:
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    return MappingProxyType(
        {
            model_key: lyria_model_info
            for model_key, raw_model_info in GetModelCostMap.load_local_model_cost_map().items()
            if (lyria_model_info := _validate_vertex_ai_lyria_model_info(raw_model_info)) is not None
        }
    )


def _vertex_ai_lyria_model_key(model: str) -> str:
    return model if model.startswith("vertex_ai/") else f"vertex_ai/{model}"


def _vertex_ai_lyria_generation_cost(model_info: VertexAILyriaModelInfo | None) -> float | None:
    return None if model_info is None else model_info.get("output_cost_per_image")


def get_vertex_ai_lyria_model_info(model: str) -> VertexAILyriaModelInfo | None:
    model_key: Final = _vertex_ai_lyria_model_key(model)
    runtime_model_info: Final = _validate_vertex_ai_lyria_model_info(litellm.model_cost.get(model_key))
    return runtime_model_info or _bundled_vertex_ai_lyria_model_infos().get(model_key)


def get_vertex_ai_lyria_generation_cost(model: str) -> float | None:
    model_key: Final = _vertex_ai_lyria_model_key(model)
    runtime_cost: Final = _vertex_ai_lyria_generation_cost(
        _validate_vertex_ai_lyria_model_info(litellm.model_cost.get(model_key))
    )
    if runtime_cost is not None:
        return runtime_cost
    return _vertex_ai_lyria_generation_cost(_bundled_vertex_ai_lyria_model_infos().get(model_key))


class VertexAIError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict | httpx.Headers | None = None,
        body: dict[str, object] | None = None,  # mutable-ok: BaseLLMException stores body as a dict
    ):
        super().__init__(message=message, status_code=status_code, headers=headers, body=body)


def redact_vertex_ai_metadata_from_logged_object(obj: object) -> None:
    if isinstance(obj, dict):
        for field in VERTEX_AI_PROVIDER_METADATA_FIELDS:
            if field in obj:
                obj[field] = []
        hidden_params = obj.get("_hidden_params")
        if isinstance(hidden_params, dict):
            for field in VERTEX_AI_PROVIDER_METADATA_FIELDS:
                hidden_params.pop(field, None)
        return

    for field in VERTEX_AI_PROVIDER_METADATA_FIELDS:
        if hasattr(obj, field):
            setattr(obj, field, [])
    hidden_params = getattr(obj, "_hidden_params", None)
    if isinstance(hidden_params, dict):
        for field in VERTEX_AI_PROVIDER_METADATA_FIELDS:
            hidden_params.pop(field, None)


_LITELLM_PARAMS: Final = TypeAdapter(Mapping[str, object])
_CALLER_LABELS: Final = TypeAdapter(object)


def vertex_request_labels_from_litellm_params(
    litellm_params: Mapping[str, object] | None,
) -> dict[str, str] | None:
    """
    Build Vertex/GCP billing labels from LiteLLM user metadata on ``litellm_params``:
    ``metadata`` (``completion(..., metadata=...)``) or ``litellm_metadata``,
    using ``requester_metadata`` string key-value pairs (same convention as Gemini).
    ``metadata`` is tried first when both are present.
    """
    sources: Final = vertex_metadata_sources(litellm_params or {})
    candidates: Final = (dict(string_labels(source.get("requester_metadata"))) for source in sources)
    return next((labels for labels in candidates if labels), None)


def pop_vertex_caller_labels(
    optional_params: dict[str, object] | None,
    litellm_params: Mapping[str, object] | None,
) -> dict[str, str] | None:
    """
    Pop the caller's optional ``labels`` (Gemini-style), falling back to ``requester_metadata``
    on ``litellm_params["metadata"]`` / ``litellm_params["litellm_metadata"]``.
    """
    raw: Final = (
        _CALLER_LABELS.validate_python(optional_params.pop("labels", None)) if optional_params is not None else None
    )
    return dict(string_labels(raw)) or vertex_request_labels_from_litellm_params(litellm_params)


def pop_vertex_request_labels(
    optional_params: dict[str, object] | None,
    litellm_params: Mapping[str, object] | None,
) -> dict[str, str] | None:
    """
    The caller's labels from ``pop_vertex_caller_labels``, plus the proxy identity
    ``litellm.vertex_request_label_fields`` allows.
    """
    request_params: Final = _LITELLM_PARAMS.validate_python(litellm_params or {})
    labels: Final = pop_vertex_caller_labels(optional_params, request_params)
    allowed_fields: Final = vertex_request_label_fields()
    if not allowed_fields:
        return labels
    resolved: Final = resolve_vertex_request_labels(allowed_fields, labels, request_params, VERTEX_REQUEST_LABELS_MAX)
    return dict(resolved) if resolved else None


def vertex_top_level_request_fields(
    request_fields: Mapping[str, object] | None,
    litellm_params: GenericLiteLLMParams,
) -> Mapping[str, object] | None:
    """The caller's top-level body fields with ``labels`` replaced by ``pop_vertex_request_labels`` while the setting is on."""
    if not vertex_request_label_fields():
        return request_fields
    fields: Final = request_fields or {}
    unlabelled: Final = {name: value for name, value in fields.items() if name != "labels"}
    labels: Final = pop_vertex_request_labels({"labels": fields.get("labels")}, dict(litellm_params))
    return {**unlabelled, "labels": labels} if labels else unlabelled


class VertexAIModelRoute(str, Enum):
    """Enum for Vertex AI model routing"""

    PARTNER_MODELS = "partner_models"
    GEMINI = "gemini"
    GEMMA = "gemma"
    BGE = "bge"
    MODEL_GARDEN = "model_garden"
    NON_GEMINI = "non_gemini"
    OPENAI_COMPATIBLE = "openai"
    AGENT_ENGINE = "agent_engine"


VERTEX_AI_MODEL_ROUTES: Final = [f"{route.value}/" for route in VertexAIModelRoute]


def get_vertex_ai_model_route(model: str, litellm_params: Mapping[str, object] | None = None) -> VertexAIModelRoute:
    """
    Determine which handler to use for a Vertex AI model based on the model name.

    Args:
        model: The model name (e.g., "llama3-405b", "gemini-pro", "gemma/gemma-3-12b-it", "xai/grok-4.1-fast-non-reasoning")
        litellm_params: Optional litellm parameters dict that may contain base_model for routing

    Returns:
        VertexAIModelRoute: The route enum indicating which handler should be used

    Examples:
        >>> get_vertex_ai_model_route("llama3-405b")
        VertexAIModelRoute.PARTNER_MODELS

        >>> get_vertex_ai_model_route("gemini-pro")
        VertexAIModelRoute.GEMINI

        >>> get_vertex_ai_model_route("gemma/gemma-3-12b-it")
        VertexAIModelRoute.GEMMA

        >>> get_vertex_ai_model_route("xai/grok-4.1-fast-non-reasoning")
        VertexAIModelRoute.MODEL_GARDEN

        >>> get_vertex_ai_model_route("1234567890", {"api_base": "http://10.96.32.8"})
        VertexAIModelRoute.GEMINI  # Numeric endpoints with api_base use HTTP path
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
        VertexAIPartnerModels,
    )

    base_model: Final = litellm_params.get("base_model") if litellm_params else None
    if isinstance(base_model, str) and "gemini" in base_model:
        return VertexAIModelRoute.GEMINI

    # Check for agent_engine models (Reasoning Engines)
    if "agent_engine/" in model:
        return VertexAIModelRoute.AGENT_ENGINE

    # Check if numeric endpoint ID with custom api_base (PSC endpoint)
    # Route to GEMINI (HTTP path) to support PSC endpoints properly
    if model.isdigit() and litellm_params and litellm_params.get("api_base"):
        return VertexAIModelRoute.GEMINI

    # Check for partner models (llama, mistral, claude, etc.)
    if VertexAIPartnerModels.is_vertex_partner_model(model=model):
        return VertexAIModelRoute.PARTNER_MODELS

    # Check for BGE models
    if "bge/" in model or "bge" in model.lower():
        return VertexAIModelRoute.BGE

    # Check for gemma models
    if "gemma/" in model:
        return VertexAIModelRoute.GEMMA

    # Check for model garden OpenAI-compatible publisher models.
    # Examples:
    # - openai/gpt-oss-120b-maas
    # - xai/grok-4.1-fast-non-reasoning
    if "openai" in model or model.startswith("xai/"):
        return VertexAIModelRoute.MODEL_GARDEN

    # Check for gemini models
    if "gemini" in model:
        return VertexAIModelRoute.GEMINI

    # Default to non-gemini (legacy vertex models like chat-bison, text-bison, etc.)
    return VertexAIModelRoute.NON_GEMINI


GEMINI_API_ROUTES: Final = frozenset({VertexAIModelRoute.GEMINI, VertexAIModelRoute.NON_GEMINI})


def uses_vertex_gemini_api(model: str, litellm_params: Mapping[str, object] | None = None) -> bool:
    return get_vertex_ai_model_route(model, litellm_params) in GEMINI_API_ROUTES


def get_supports_system_message(
    model: str, custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"]
) -> bool:
    try:
        _custom_llm_provider = custom_llm_provider
        if custom_llm_provider == "vertex_ai_beta":
            _custom_llm_provider = "vertex_ai"
        supports_system_message = supports_system_messages(model=model, custom_llm_provider=_custom_llm_provider)

        # Vertex Models called in the `/gemini` request/response format also support system messages
        if litellm.VertexGeminiConfig.is_model_gemini_spec_model(model):
            supports_system_message = True
    except Exception as e:
        verbose_logger.warning(
            "Unable to identify if system message supported. Defaulting to 'False'. Received error message - %s\nAdd it here - https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json",
            e,
        )
        supports_system_message = False

    return supports_system_message


def get_supports_response_schema(
    model: str, custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"]
) -> bool:
    _custom_llm_provider = custom_llm_provider
    if custom_llm_provider == "vertex_ai_beta":
        _custom_llm_provider = "vertex_ai"

    _supports_response_schema: Final = supports_response_schema(model=model, custom_llm_provider=_custom_llm_provider)

    return _supports_response_schema


def supports_response_json_schema(model: str, custom_llm_provider: str | None = None) -> bool:
    """Gemini 1.x only takes the OpenAPI-style responseSchema. Every later Gemini model, numbered or not,
    takes responseJsonSchema, which keeps additionalProperties and standard lowercase JSON Schema types."""
    return gemini_row_flag(model, "gemini_supports_response_json_schema", custom_llm_provider=custom_llm_provider)


from typing import Literal

all_gemini_url_modes = Literal["chat", "embedding", "batch_embedding", "image_generation", "count_tokens"]


def get_vertex_base_model_name(model: str) -> str:
    """
    Strip routing prefixes from model name for PSC/endpoint URL construction.

    Patterns like "bge/", "gemma/", "openai/" are used for internal routing but
    should not appear in the actual endpoint URL. Routing prefixes are derived
    from VertexAIModelRoute enum values.

    Args:
        model: The model name with potential prefix (e.g., "bge/123456", "gemma/gemma-3-12b-it")

    Returns:
        str: The model name without routing prefix (e.g., "123456", "gemma-3-12b-it")

    Examples:
        >>> get_vertex_base_model_name("bge/378943383978115072")
        "378943383978115072"

        >>> get_vertex_base_model_name("gemma/gemma-3-12b-it")
        "gemma-3-12b-it"

        >>> get_vertex_base_model_name("xai/grok-4.1-fast-non-reasoning")
        "grok-4.1-fast-non-reasoning"

        >>> get_vertex_base_model_name("1234567890")
        "1234567890"
    """
    # Derive routing prefixes from VertexAIModelRoute enum
    # Map specific routes to their prefixes (some routes like PARTNER_MODELS, GEMINI don't have prefixes)
    for route in VERTEX_AI_MODEL_ROUTES:
        if model.startswith(route):
            return model.replace(route, "", 1)

    return model


def vertex_model_garden_model_id_in_json_body(model: str) -> bool:
    """
    Vertex catalog / publisher models are addressed as publisher/model (e.g.
    xai/grok-4.1-fast-reasoning) on the shared OpenAPI URL, with the id in the JSON body.

    Deployed Model Garden endpoints are typically a single segment (often numeric)
    and use .../endpoints/{ENDPOINT_ID}/chat/completions with an empty model field.
    """
    return "/" in model


def is_vertex_self_deployed_openai_compatible_endpoint(model: str) -> bool:
    local_model: Final = model.removeprefix("vertex_ai/")
    route: Final = get_vertex_ai_model_route(local_model)
    if route == VertexAIModelRoute.GEMMA:
        return True
    return route == VertexAIModelRoute.MODEL_GARDEN and not vertex_model_garden_model_id_in_json_body(
        get_vertex_base_model_name(local_model)
    )


def get_vertex_ai_fine_tuned_endpoint_id(model: str) -> str | None:
    """
    Fine-tuned Gemini deployments are addressed by a numeric endpoint id,
    configured as `vertex_ai/<id>` or `vertex_ai/gemini/<id>`.

    Returns the endpoint id, or None when `model` is a regular publisher model.
    Mirrors the online chat path in `_get_vertex_url`, which sends numeric
    models to `endpoints/{id}` instead of `publishers/google/models/{model}`.
    """
    candidate: Final = model.split("/")[-1] if "gemini/" in model else model
    return candidate if candidate.isdigit() else None


_CONTAINING_MULTI_REGIONS: Final = (("us-", "us"), ("europe-", "eu"))


def containing_multi_region(location: str) -> str:
    return next((region for prefix, region in _CONTAINING_MULTI_REGIONS if location.startswith(prefix)), location)


def validate_vertex_location(vertex_location: str | None) -> str:
    """
    Validate a Vertex AI location before interpolating it into a request host or
    URL path.

    ``vertex_location`` is client-controllable on the proxy (it flows in from the
    request body), so it must never be trusted verbatim in a URL or an attacker
    could point the host at their own server and exfiltrate the admin's Google
    access token. Allow the special ``global`` control plane and otherwise require
    a lowercase alphanumeric-plus-hyphen token (e.g. ``us``, ``us-central1``,
    ``eu``), which rejects host injection like ``attacker.example/`` or
    ``evil.com#``.
    """
    if vertex_location == "global":
        return vertex_location
    if vertex_location is None:
        raise ValueError("vertex_location is required")
    if not re.match(r"^[a-z][a-z0-9-]*$", vertex_location):
        raise ValueError("Invalid vertex_location format")
    return vertex_location


def get_vertex_base_url(
    vertex_location: str | None,
) -> str:
    """
    Get the base URL for Vertex AI API calls.

    - ``global`` uses the global control plane host.
    - Multi-region geographies (e.g. ``us``, ``eu``) use ``aiplatform.{geo}.rep.googleapis.com``.
    - Regional locations (e.g. ``us-central1``) use ``{region}-aiplatform.googleapis.com``.
    """
    validated_location: Final = validate_vertex_location(vertex_location)
    if validated_location == "global":
        return "https://aiplatform.googleapis.com"
    if "-" not in validated_location:
        return f"https://aiplatform.{validated_location}.rep.googleapis.com"
    return f"https://{validated_location}-aiplatform.googleapis.com"


def _get_embedding_url(
    model: str,
    vertex_project: str | None,
    vertex_location: str | None,
    vertex_api_version: Literal["v1", "v1beta1"],
) -> tuple[str, str]:
    """
    Get URL for embedding models.

    Handles special patterns:
    - bge/endpoint_id -> strips to endpoint_id for endpoints/ routing
    - numeric model -> routes to endpoints/
    - regular model -> routes to publishers/google/models/
    - models with uses_embed_content flag -> use embedContent endpoint instead of predict
    """
    original_model: Final = model
    model = get_vertex_base_model_name(model=model)

    try:
        model_info: Final = litellm.get_model_info(
            model=original_model,
            custom_llm_provider="vertex_ai",
        )
        uses_embed_content = model_info.get("uses_embed_content", False)
    except Exception:
        uses_embed_content = False

    endpoint: Final = "embedContent" if uses_embed_content else "predict"

    base_url: Final = get_vertex_base_url(vertex_location)

    if model.isdigit():
        url = f"{base_url}/{vertex_api_version}/projects/{vertex_project}/locations/{vertex_location}/endpoints/{model}:{endpoint}"
    else:
        url = f"{base_url}/v1/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/{model}:{endpoint}"

    return url, endpoint


def get_vertex_url(
    mode: all_gemini_url_modes,
    model: str,
    stream: bool | None,
    vertex_project: str | None,
    vertex_location: str | None,
    vertex_api_version: Literal["v1", "v1beta1"],
) -> tuple[str, str]:
    url: str | None = None
    endpoint: str | None = None

    model = litellm.VertexGeminiConfig.get_model_for_vertex_ai_url(model=model)

    if mode == "chat":
        ### SET RUNTIME ENDPOINT ###
        endpoint = "generateContent"
        base_url = get_vertex_base_url(vertex_location)

        if stream is True:
            endpoint = "streamGenerateContent"

        # if model is only numeric chars then it's a fine tuned gemini model
        # model = 4965075652664360960
        # send to this url: url = f"{base_url}/{version}/projects/{vertex_project}/locations/{vertex_location}/endpoints/{model}:{endpoint}"
        if model.isdigit():
            # It's a fine-tuned Gemini model - use endpoints/ path
            url = f"{base_url}/{vertex_api_version}/projects/{vertex_project}/locations/{vertex_location}/endpoints/{model}:{endpoint}"
        else:
            # Regular model - use publishers/google/models/ path
            url = f"{base_url}/{vertex_api_version}/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/{model}:{endpoint}"

        if stream is True:
            url += "?alt=sse"
    elif mode == "embedding":
        return _get_embedding_url(
            model=model,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_api_version=vertex_api_version,
        )
    elif mode == "image_generation":
        endpoint = "predict"
        base_url = get_vertex_base_url(vertex_location)
        if model.isdigit():
            # Numeric model -> custom endpoint
            url = f"{base_url}/{vertex_api_version}/projects/{vertex_project}/locations/{vertex_location}/endpoints/{model}:{endpoint}"
        else:
            # Regular model -> publisher model
            url = f"{base_url}/v1/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/{model}:{endpoint}"
    elif mode == "count_tokens":
        endpoint = "countTokens"
        base_url = get_vertex_base_url(vertex_location)
        url = f"{base_url}/{vertex_api_version}/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/{model}:{endpoint}"
    if not url or not endpoint:
        raise ValueError(f"Unable to get vertex url/endpoint for mode: {mode}")
    return url, endpoint


_get_vertex_url = get_vertex_url


def get_gemini_url(
    mode: all_gemini_url_modes,
    model: str,
    stream: bool | None,
) -> tuple[str, str]:
    """Build the Gemini API URL for the given mode.

    The API key is NOT included in the URL. Callers must pass it via the
    ``x-goog-api-key`` header instead to avoid leaking credentials in
    error tracebacks.
    """
    _gemini_model_name: Final = f"models/{model}"
    api_version: Final = (
        "v1alpha" if gemini_row_flag(model, "gemini_uses_v1alpha_api", custom_llm_provider="gemini") else "v1beta"
    )

    if mode == "chat":
        endpoint = "generateContent"
        if stream is True:
            endpoint = "streamGenerateContent"
            url = f"https://generativelanguage.googleapis.com/{api_version}/{_gemini_model_name}:{endpoint}?alt=sse"
        else:
            url = f"https://generativelanguage.googleapis.com/{api_version}/{_gemini_model_name}:{endpoint}"
    elif mode == "embedding":
        endpoint = "embedContent"
        url = f"https://generativelanguage.googleapis.com/v1beta/{_gemini_model_name}:{endpoint}"
    elif mode == "batch_embedding":
        endpoint = "batchEmbedContents"
        url = f"https://generativelanguage.googleapis.com/v1beta/{_gemini_model_name}:{endpoint}"
    elif mode == "count_tokens":
        endpoint = "countTokens"
        url = f"https://generativelanguage.googleapis.com/v1beta/{_gemini_model_name}:{endpoint}"
    elif mode == "image_generation":
        raise ValueError(
            "LiteLLM's `gemini/` route does not support image generation yet. Let us know if you need this feature by opening an issue at https://github.com/BerriAI/litellm/issues"
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return url, endpoint


_get_gemini_url = get_gemini_url


def check_text_in_content(parts: Sequence[PartType]) -> bool:
    """
    check that user_content has 'text' parameter.
        - Known Vertex Error: Unable to submit request because it must have a text parameter.
        - 'text' param needs to be present (empty strings are valid)
        - Relevant Issue: https://github.com/BerriAI/litellm/issues/5515
    """
    has_text_param = False
    for part in parts:
        if "text" in part and part.get("text") is not None:
            has_text_param = True

    return has_text_param


_check_text_in_content = check_text_in_content


def _fix_enum_empty_strings(schema, depth: int = 0):
    """Fix empty strings in enum values by replacing them with None. Gemini doesn't accept empty strings in enums."""
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema.")

    if not isinstance(schema, dict):
        return

    if "enum" in schema and isinstance(schema["enum"], list):
        schema["enum"] = [None if value == "" else value for value in schema["enum"]]

    # Reuse existing recursion pattern from convert_anyof_null_to_nullable
    properties: Final = schema.get("properties", None)
    if properties is not None:
        for _, value in properties.items():
            _fix_enum_empty_strings(value, depth=depth + 1)

    items: Final = schema.get("items", None)
    if items is not None:
        _fix_enum_empty_strings(items, depth=depth + 1)

    for branch in _list_field(schema, "anyOf"):
        _fix_enum_empty_strings(branch, depth=depth + 1)


GEMINI_MAX_ENUM_BYTES: Final = 2000
_GEMINI_EXACT_INT_MAX: Final = 2**53 - 1


def _gemini_integer_enum_value(value: object) -> str | None:
    match value:
        case bool():
            return None
        case int() if -_GEMINI_EXACT_INT_MAX <= value <= _GEMINI_EXACT_INT_MAX:
            return str(int(value))
        case str() if (
            re.fullmatch(r"-?[0-9]{1,16}", value) and -_GEMINI_EXACT_INT_MAX <= int(value) <= _GEMINI_EXACT_INT_MAX
        ):
            return str(int(value))
        case _:
            return None


def _gemini_integer_enum(values: Sequence[object]) -> tuple[str, ...] | None:
    if not values:
        return None
    converted: Final = tuple(text for value in values if (text := _gemini_integer_enum_value(value)) is not None)
    return converted if len(converted) == len(values) else None


def _json_children(node: JsonValue) -> Iterable[JsonValue]:
    match node:
        case dict():
            return node.values()
        case list():
            return node
        case _:
            return ()


def _enum_bytes(node: JsonValue) -> int:
    match node:
        case {"enum": list() as values}:
            return sum(len(str(value).encode()) for value in values)
        case _:
            return 0


def _is_integer_enum(node: JsonValue) -> bool:
    match node:
        case {"enum": list()}:
            return str(node.get("type")).lower() == "integer"
        case _:
            return False


def _json_nodes(schema: JsonValue) -> Iterator[JsonValue]:
    on_path: Final = {id(schema)}
    frames: Final = [(schema, iter(_json_children(schema)))]
    yield schema
    while frames:
        node, children = frames[-1]
        if (child := next((c for c in children if isinstance(c, (dict, list)) and id(c) not in on_path), None)) is None:
            frames.pop()
            on_path.discard(id(node))
            continue
        yield child
        on_path.add(id(child))
        frames.append((child, iter(_json_children(child))))


def has_const(schema: JsonValue) -> bool:
    return any(isinstance(node, dict) and "const" in node for node in _json_nodes(schema))


def has_ref(schema: JsonValue) -> bool:
    return any(isinstance(node, dict) and "$ref" in node for node in _json_nodes(schema))


def _may_hold_a_ref(schema: object) -> bool:
    try:
        return '"$ref"' in json.dumps(schema, default=str, skipkeys=True)
    except (ValueError, RecursionError):
        return True


def enums_fit(request_parts: JsonValue) -> bool:
    return all(total <= GEMINI_MAX_ENUM_BYTES for total in accumulate(map(_enum_bytes, _json_nodes(request_parts))))


def _integer_enums_fit(schema: JsonValue) -> bool:
    return enums_fit(schema) or not any(map(_is_integer_enum, _json_nodes(schema)))


_GeminiRequestPart = TypeVar("_GeminiRequestPart")
MAX_ANYOF_MERGE_GROWTH_BYTES: Final = 10_000


@dataclass(frozen=True, slots=True)
class AnyOfMergeBudget:
    bytes_left: int = MAX_ANYOF_MERGE_GROWTH_BYTES
    may_copy_enums: bool = True
    copied_enums: bool = False
    skipped_a_merge: bool = False
    inlined_defs_bytes_left: int = DEFS_MAX_INLINED_BYTES


_FULL_MERGE_BUDGET: Final = AnyOfMergeBudget()


def _defs_past_limit_error(what_goes_past: str) -> DefsInliningBudgetExceededError:
    return DefsInliningBudgetExceededError(
        f"{what_goes_past} past the {DEFS_MAX_INLINED_BYTES:,} byte limit. "
        "Reference shared $defs less often or flatten the schema."
    )


def raise_if_defs_expand_past_the_limit(json_schema: Mapping[str, object], schema_name: str) -> None:
    if defs_expand_past(json_schema, DEFS_MAX_INLINED_BYTES, estimate_bytes=estimate_json_structure_bytes):
        raise _defs_past_limit_error(f"Expanding the $ref definitions of {schema_name} takes it")


def _function_name_and_parameters(tool: JsonValue) -> tuple[str, Mapping[str, JsonValue]] | None:
    match tool:
        case {"function": {"name": str() as name, "parameters": dict() as parameters}}:
            return name, parameters
        case _:
            return None


def _root_defs(parameters: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return cast("Mapping[str, JsonValue]", root_defs_of(parameters))  # cast-ok: definitions are parts of the schema


def _defs_bytes_inlined_within(body: Mapping[str, JsonValue], defs: Mapping[str, object], bytes_left: int) -> int:
    return inlined_defs_bytes_at_least(body, defs, bytes_left + 1, estimate_bytes=estimate_sent_json_bytes)


def _ref_name(branch: JsonValue) -> str | None:
    match branch:
        case {"$ref": str() as ref}:
            return ref.split("/")[-1]
        case _:
            return None


def _is_typed_union(node: Mapping[str, JsonValue] | JsonValue) -> bool:
    match node:
        case {"anyOf": list()}:
            return "type" in node or "const" in node
        case _:
            return False


def _json_items(node: JsonValue) -> Iterable[tuple[object, JsonValue]]:
    match node:
        case dict():
            return node.items()
        case list():
            return enumerate(node)
        case _:
            return ()


def _is_pure_ref(node: JsonValue) -> bool:
    match node:
        case {"$ref": str()}:
            return len(node) == 1
        case _:
            return False


def _merges_without_branch_bytes(node: JsonValue) -> bool:
    match node:
        case {"type": str() as node_type, "anyOf": list() as branches}:
            return (
                node_type not in ("object", "array")
                and _OBJECT_AND_ARRAY_FIELDS.isdisjoint(node)
                and not any(map(_is_vacuous, branches))
            )
        case _:
            return False


_KeptMarks: TypeAlias = tuple[JsonValue, bool, bool, bool, Iterator[tuple[object, JsonValue]]]


def _kept_marks(key: object, child: JsonValue, parent: _KeptMarks) -> _KeptMarks:
    _, kept, own_union, spares_refs, _ = parent
    inherited: Final = kept and not (spares_refs and _is_pure_ref(child))
    return (
        child,
        inherited or key in ("$defs", "definitions") or _is_typed_union(child),
        not inherited and _merges_without_branch_bytes(child),
        key == "anyOf" and own_union,
        iter(_json_items(child)),
    )


def _json_nodes_kept_as_written(schema: JsonValue) -> Iterator[tuple[JsonValue, bool, bool]]:
    on_path: Final = {id(schema)}
    frames: Final = [(schema, False, False, False, iter(_json_items(schema)))]
    while frames:
        node, _, _, _, items = frames[-1]
        if (
            item := next(((key, child) for key, child in items if _is_unvisited_container(child, on_path)), None)
        ) is None:
            frames.pop()
            on_path.discard(id(node))
            continue
        on_path.add(id(item[1]))
        frames.append(_kept_marks(*item, frames[-1]))
        yield frames[-1][:3]


def _is_unvisited_container(node: JsonValue, on_path: AbstractSet[int]) -> bool:
    return isinstance(node, (dict, list)) and id(node) not in on_path


def _ref_names(nodes: Iterable[JsonValue]) -> frozenset[str]:
    return frozenset(filter(None, map(_ref_name, nodes)))


def _merge_parent(union: Mapping[str, JsonValue]) -> Mapping[str, object]:
    return {**_without_enum(_fields_for_anyof_branches(union)), **_type_branch(union, str(union.get("type")))}


def _enum_value_types(definition: Mapping[str, JsonValue]) -> frozenset[str]:
    match definition.get("enum"):
        case list() as values:
            return frozenset(chain.from_iterable(map(_types_holding, values)))
        case _:
            return frozenset()


def _merge_keeps_branch(
    definition: Mapping[str, JsonValue], union: Mapping[str, JsonValue], enum_types: AbstractSet[str]
) -> bool:
    parent: Final = _merge_parent(union)
    json_type: Final = _merged_type(_branch_types(definition), str(parent.get("type")))
    if json_type is None:
        return False
    const: Final = definition.get("const", parent.get("const"))
    if isinstance(const, (bool, int, float, str)) and not _json_type_holds(json_type, const):
        return False
    if json_type not in _ENUM_VALUE_TYPES:
        return True
    if "enum" in definition:
        return not isinstance(definition["enum"], list) or json_type in enum_types
    if not isinstance(parent.get("enum"), list):
        return True
    return any(_json_type_holds(json_type, value) for value in _list_field(parent, "enum"))


def _branch_bytes_cancel(
    definition: Mapping[str, JsonValue], union: Mapping[str, JsonValue], enum_types: AbstractSet[str]
) -> bool:
    return (
        not _is_vacuous(definition)
        and "anyOf" not in definition
        and "$ref" not in definition
        and _merge_keeps_branch(definition, union, enum_types)
    )


def _keys_kept_whole(
    definition: Mapping[str, JsonValue], unions: Sequence[Mapping[str, JsonValue]], enum_types: AbstractSet[str]
) -> frozenset[str] | None:
    if not all(_branch_bytes_cancel(definition, union, enum_types) for union in unions):
        return None
    return frozenset(definition).intersection(
        {"enum", *_OBJECT_AND_ARRAY_FIELDS, *chain.from_iterable(map(_fields_for_anyof_branches, unions))}
    )


def _keys_a_merge_reads_whole(
    definition: JsonValue, unions: Sequence[Mapping[str, JsonValue]]
) -> frozenset[str] | None:
    match definition:
        case dict():
            return _keys_kept_whole(definition, unions, _enum_value_types(definition))
        case _:
            return None


def _resolved_branch(branch: JsonValue, defs: Mapping[str, JsonValue]) -> JsonValue:
    match branch:
        case {"$ref": str() as ref}:
            return defs.get(ref.split("/")[-1])
        case _:
            return branch


def _is_a_whole_branch(branch: JsonValue) -> bool:
    match branch:
        case dict():
            return not _is_vacuous(branch) and "$ref" not in branch
        case _:
            return False


def _merges_whole_branches(union: JsonValue, defs: Mapping[str, JsonValue]) -> bool:
    return all(_is_a_whole_branch(_resolved_branch(branch, defs)) for branch in _union_branches(union))


def _holds_local_defs(node: JsonValue) -> bool:
    return isinstance(node, dict) and ("$defs" in node or "definitions" in node)


def _pure_ref_branches(union: JsonValue) -> Iterator[tuple[str, Mapping[str, JsonValue]]]:
    match union:
        case {"anyOf": list() as branches}:
            return ((name, union) for branch in branches if _is_pure_ref(branch) and (name := _ref_name(branch)))
        case _:
            return iter(())


def _union_branches(union: JsonValue) -> Sequence[JsonValue]:
    match union:
        case {"anyOf": list() as branches}:
            return branches
        case _:
            return ()


def _use_name(use: tuple[str, Mapping[str, JsonValue]]) -> str:
    return use[0]


def _refs_under(definition: JsonValue, keys: AbstractSet[str]) -> frozenset[str]:
    match definition:
        case dict():
            return _ref_names(chain.from_iterable(_json_nodes(definition[key]) for key in keys if key in definition))
        case _:
            return frozenset()


def _defs_reached_from(roots: AbstractSet[str], defs: Mapping[str, JsonValue]) -> frozenset[str]:
    reached: Final = set(roots)
    frontier: Final = list(roots)
    while frontier:
        if fresh := _ref_names(_json_nodes(defs.get(frontier.pop()))) - reached:
            reached.update(fresh)
            frontier.extend(fresh)
    return frozenset(reached)


@dataclass(frozen=True, slots=True)
class _DefsKeptAsWritten:
    whole: frozenset[str]
    keys: Mapping[str, frozenset[str]]


def _defs_kept_as_written(body: Mapping[str, JsonValue], defs: Mapping[str, JsonValue]) -> _DefsKeptAsWritten:
    parts: Final = cast(JsonValue, [body, *defs.values()])  # cast-ok: the tool's schema parts are JSON
    marked: Final = tuple(_json_nodes_kept_as_written(parts))
    splits: Final = not any(_holds_local_defs(node) for node, _, _ in marked)
    unions: Final = tuple(
        (node, splits and _merges_whole_branches(node, defs)) for node, _, own_union in marked if own_union
    )
    uses: Final = sorted(
        chain.from_iterable(_pure_ref_branches(union) for union, whole in unions if whole), key=_use_name
    )
    unsplit_refs: Final = _ref_names(
        chain.from_iterable(_union_branches(union) for union, whole in unions if not whole)
    )
    unions_by_def: Final = {name: tuple(union for _, union in group) for name, group in groupby(uses, key=_use_name)}
    keys_by_def: Final = {
        name: _keys_a_merge_reads_whole(defs.get(name), unions) for name, unions in unions_by_def.items()
    }
    split: Final = {name: keys for name, keys in keys_by_def.items() if keys is not None}
    roots: Final = _ref_names(node for node, kept, _ in marked if kept).union(
        unsplit_refs,
        frozenset(keys_by_def) - frozenset(split),
        *(_refs_under(defs.get(name), keys) for name, keys in split.items()),
    )
    whole: Final = _defs_reached_from(roots, defs)
    return _DefsKeptAsWritten(
        whole, MappingProxyType({name: keys for name, keys in split.items() if name not in whole})
    )


def _def_gemini_receives(
    definition: JsonValue, kept: _DefsKeptAsWritten, name: str, types_keeping_enums: AbstractSet[str]
) -> JsonValue:
    if name in kept.whole:
        return definition
    received: Final = _schema_gemini_receives(definition, types_keeping_enums)
    keys: Final = kept.keys.get(name, frozenset())
    match definition, received:
        case dict(), dict() if keys:
            return {
                key: definition[key] if key in keys else received[key]
                for key in definition
                if key in keys or key in received
            }
        case _:
            return received


def _schema_parts_gemini_receives(
    body: Mapping[str, JsonValue],
    defs: Mapping[str, JsonValue],
    kept_as_written: _DefsKeptAsWritten,
    bytes_left: int,
    types_keeping_enums: AbstractSet[str],
) -> tuple[dict[str, JsonValue], Mapping[str, object], int]:
    received_body: Final = _node_gemini_receives(body, types_keeping_enums)
    received_defs: Final = defs_with_alias_chains_shortened(
        received_body,
        {
            name: _def_gemini_receives(definition, kept_as_written, name, types_keeping_enums)
            for name, definition in defs.items()
        },
    )
    return received_body, received_defs, _defs_bytes_inlined_within(received_body, received_defs, bytes_left)


def _schema_parts_to_inline_within(
    body: dict[str, JsonValue], defs: Mapping[str, JsonValue], bytes_left: int, sends_integer_enums: bool = False
) -> tuple[dict[str, JsonValue], Mapping[str, object], int]:
    as_written: Final = defs_with_alias_chains_shortened(body, defs)
    bytes_as_written: Final = _defs_bytes_inlined_within(body, as_written, bytes_left)
    if bytes_as_written <= bytes_left or any(map(_sends_a_ref_as_written, (body, *defs.values()))):
        return body, as_written, bytes_as_written
    kept_as_written: Final = _defs_kept_as_written(body, defs)
    with_integer_enums: Final = (
        _schema_parts_gemini_receives(body, defs, kept_as_written, bytes_left, _TYPES_KEEPING_ENUMS_WITH_INTEGER_ENUMS)
        if sends_integer_enums
        else None
    )
    if with_integer_enums is not None and with_integer_enums[2] <= bytes_left:
        return with_integer_enums
    return _schema_parts_gemini_receives(body, defs, kept_as_written, bytes_left, _TYPES_KEEPING_ENUMS)


def _gemini_receives_every_part(body: Mapping[str, JsonValue], defs: Mapping[str, JsonValue]) -> bool:
    return _node_gemini_receives(body, _TYPES_KEEPING_ENUMS) == body and all(
        _schema_gemini_receives(definition, _TYPES_KEEPING_ENUMS) == definition for definition in defs.values()
    )


def _defs_bytes_inlined_at_least(parameters: Mapping[str, JsonValue], bytes_left: int) -> int:
    if not _may_hold_a_ref(parameters):
        return 0
    body: Final = {key: value for key, value in parameters.items() if key not in ("$defs", "definitions")}
    return _schema_parts_to_inline_within(body, _root_defs(parameters), bytes_left)[2]


def _defs_bytes_left_after(bytes_left: int, parameters: Mapping[str, JsonValue]) -> int:
    return bytes_left - _defs_bytes_inlined_at_least(parameters, bytes_left)


def _defs_past_shared_limit_error(schema_name: str, after_earlier_tools: bool) -> DefsInliningBudgetExceededError:
    together: Final = " and the tools before it" if after_earlier_tools else ""
    return _defs_past_limit_error(
        f"Inlining the $ref definitions of {schema_name}{together} takes the definitions copied for this request"
    )


def raise_if_tools_inline_defs_past_the_limit(tools: Iterable[JsonValue]) -> None:
    named_parameters: Final = tuple(filter(None, map(_function_name_and_parameters, tools)))
    bytes_left_after_each: Final = accumulate(
        (parameters for _, parameters in named_parameters), _defs_bytes_left_after, initial=DEFS_MAX_INLINED_BYTES
    )
    past_the_limit: Final = next(
        (
            named
            for named, bytes_left in zip(named_parameters, islice(bytes_left_after_each, 1, None))
            if bytes_left < 0
        ),
        None,
    )
    if past_the_limit is not None:
        name, parameters = past_the_limit
        raise _defs_past_shared_limit_error(
            f"tool '{name}'",
            after_earlier_tools=_defs_bytes_inlined_at_least(parameters, DEFS_MAX_INLINED_BYTES)
            <= DEFS_MAX_INLINED_BYTES,
        )


@contextmanager
def defs_inlining_errors_as_context_window_errors(model: str, llm_provider: str) -> Generator[None, None, None]:
    try:
        yield
    except DefsInliningBudgetExceededError as error:
        raise litellm.ContextWindowExceededError(message=str(error), model=model, llm_provider=llm_provider) from error


def with_integer_enums_that_fit(
    build: Callable[[bool], _GeminiRequestPart], send_integer_enums: bool
) -> _GeminiRequestPart:
    if not send_integer_enums:
        return build(False)
    with_integer_enums: Final = build(True)
    if _integer_enums_fit(
        cast(JsonValue, with_integer_enums)  # cast-ok: built tools and schemas are JSON request data
    ):
        return with_integer_enums
    verbose_logger.debug(
        "Gemini integer enums dropped: the request's enum values exceed %s bytes", GEMINI_MAX_ENUM_BYTES
    )
    return build(False)


def with_pins_that_fit(build: Callable[[bool], _GeminiRequestPart], pin_consts: bool) -> _GeminiRequestPart:
    if not pin_consts:
        return build(False)
    pinned: Final = build(True)
    if enums_fit(cast(JsonValue, pinned)):  # cast-ok: built tools and schemas are JSON
        return pinned
    verbose_logger.debug(
        "Gemini consts sent unpinned: the request's enum values exceed %s bytes", GEMINI_MAX_ENUM_BYTES
    )
    return build(False)


def with_merges_that_fit(
    build: Callable[[bool], tuple[_GeminiRequestPart, AnyOfMergeBudget]],
) -> _GeminiRequestPart:
    copying, budget = build(True)
    if not budget.copied_enums or enums_fit(cast(JsonValue, copying)):  # cast-ok: built tools and schemas are JSON
        return copying
    verbose_logger.debug(
        "Gemini anyOf merges that copy enum values skipped: the request's enum values exceed %s bytes",
        GEMINI_MAX_ENUM_BYTES,
    )
    return build(False)[0]


def with_enums_that_fit(
    build: Callable[[bool, bool], _GeminiRequestPart], send_integer_enums: bool, pin_consts: bool
) -> _GeminiRequestPart:
    return with_integer_enums_that_fit(
        lambda integer_enums: with_pins_that_fit(partial(build, integer_enums), pin_consts), send_integer_enums
    )


_KEYWORDS_OF_A_NON_STRING_NODE: Final = frozenset(
    {
        "type",
        "anyOf",
        "oneOf",
        "allOf",
        "$ref",
        "properties",
        "patternProperties",
        "additionalProperties",
        "items",
        "prefixItems",
    }
)


def _is_untyped_string_enum(schema: Mapping[str, JsonValue]) -> bool:
    values: Final = schema.get("enum")
    return (
        isinstance(values, list)
        and any(isinstance(value, str) for value in values)
        and all(value is None or isinstance(value, str) for value in values)
        and _KEYWORDS_OF_A_NON_STRING_NODE.isdisjoint(schema)
    )


def _fix_enum_types(schema: object, depth: int = 0, send_integer_enums: bool = False):
    """Make `enum` fields acceptable to Gemini / Vertex.

    Gemini / Vertex APIs only accept string enum values. With `send_integer_enums`,
    an integer enum of values a double holds exactly is sent as type INTEGER with the
    values as strings; the model still returns an integer.
    On any other non-string typed property (or when `anyOf` types do not include a
    string type), the enum is removed to avoid provider validation errors.
    """
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema.")

    if not isinstance(schema, dict):
        return

    # If enum exists but type is not string (and anyOf doesn't include string), drop enum
    if "enum" in schema and isinstance(schema["enum"], list):
        if depth > 0 and _is_untyped_string_enum(
            cast("Mapping[str, JsonValue]", schema)  # cast-ok: schemas are JSON request data
        ):
            schema["type"] = "string"  # rebind-ok: this function edits the schema in place by design
        schema_type: Final = schema.get("type")
        keep_enum = False
        if isinstance(schema_type, str) and schema_type.lower() == "string":
            keep_enum = True
        else:
            anyof = schema.get("anyOf")
            if isinstance(anyof, list):
                for item in anyof:
                    if isinstance(item, dict):
                        item_type = item.get("type")
                        if isinstance(item_type, str) and item_type.lower() == "string":
                            keep_enum = True
                            break

        if not keep_enum:
            is_integer_type: Final = isinstance(schema_type, str) and schema_type.lower() == "integer"
            integer_enum: Final = (
                _gemini_integer_enum(cast(Sequence[object], schema["enum"]))  # cast-ok: an untyped JSON list
                if send_integer_enums and is_integer_type
                else None
            )
            if integer_enum is not None:
                schema["enum"] = list(integer_enum)  # rebind-ok: this function edits the schema in place by design
            else:
                schema.pop("enum", None)

    # Recurse into nested structures
    properties: Final = schema.get("properties", None)
    if properties is not None:
        for _, value in properties.items():
            _fix_enum_types(value, depth=depth + 1, send_integer_enums=send_integer_enums)

    items: Final = schema.get("items", None)
    if items is not None:
        _fix_enum_types(items, depth=depth + 1, send_integer_enums=send_integer_enums)

    anyof = schema.get("anyOf", None)
    if anyof is not None and isinstance(anyof, list):
        for item in anyof:
            if isinstance(item, dict):
                _fix_enum_types(item, depth=depth + 1, send_integer_enums=send_integer_enums)


_MAP_SCHEMA_KEYWORDS: Final = frozenset({"properties", "$defs", "definitions", "patternProperties"})
_SINGLE_SCHEMA_KEYWORDS: Final = frozenset({"items", "additionalProperties", "not", "contains"})
_LIST_SCHEMA_KEYWORDS: Final = frozenset({"items", "anyOf", "oneOf", "allOf", "prefixItems"})


def _pinnable_type_of(value: JsonValue) -> Literal["boolean", "integer", "number", "string"] | None:
    match value:
        case bool():
            return "boolean"
        case int() if -_GEMINI_EXACT_INT_MAX <= value <= _GEMINI_EXACT_INT_MAX:
            return "integer"
        case float():
            return "number"
        case str():
            return "string"
        case _:
            return None


_TYPES_HOLDING: Final = MappingProxyType(
    {
        "boolean": frozenset({"boolean"}),
        "integer": frozenset({"integer", "number"}),
        "number": frozenset({"number"}),
        "string": frozenset({"string"}),
    }
)


def _declared_type_holds(
    declared_type: JsonValue, json_type: Literal["boolean", "integer", "number", "string"]
) -> bool:
    match declared_type:
        case None:
            return True
        case str():
            return declared_type.lower() in _TYPES_HOLDING[json_type]
        case list():
            return any(isinstance(item, str) and item.lower() in _TYPES_HOLDING[json_type] for item in declared_type)
        case _:
            return False


def _subschemas(keyword: str, value: JsonValue) -> Iterable[JsonValue]:
    match value:
        case dict() if keyword in _MAP_SCHEMA_KEYWORDS:
            return value.values()
        case dict() if keyword in _SINGLE_SCHEMA_KEYWORDS:
            return (value,)
        case list() if keyword in _LIST_SCHEMA_KEYWORDS:
            return value
        case _:
            return ()


_GEMINI_SCHEMA_FIELDS: Final = frozenset(get_type_hints(Schema))
_KEYWORDS_THE_BUILD_READS: Final = _GEMINI_SCHEMA_FIELDS | {"$ref", "$defs", "definitions", "oneOf", "allOf", "const"}
_KEYWORDS_AN_ENUM_NODE_READS: Final = _KEYWORDS_OF_A_NON_STRING_NODE - _KEYWORDS_THE_BUILD_READS


_TYPES_KEEPING_ENUMS: Final = frozenset({"string"})
_TYPES_KEEPING_ENUMS_WITH_INTEGER_ENUMS: Final = _TYPES_KEEPING_ENUMS | {"integer"}


def _build_drops_enum(node: Mapping[str, JsonValue], types_keeping_enums: AbstractSet[str]) -> bool:
    node_type: Final = node.get("type")
    return isinstance(node_type, str) and node_type.lower() not in types_keeping_enums and "anyOf" not in node


_KEYWORDS_BESIDE_AN_ENUM_THE_BUILD_MAY_KEEP: Final = frozenset({"anyOf", "oneOf", "allOf", "const"})
_ENUM_VALUE_TYPES: Final = ("boolean", "integer", "number", "string")


def _build_drops_listed_enum(node: Mapping[str, JsonValue], types_keeping_enums: AbstractSet[str]) -> bool:
    match node.get("type"):
        case list() as types if _KEYWORDS_BESIDE_AN_ENUM_THE_BUILD_MAY_KEEP.isdisjoint(node):
            return all(isinstance(t, str) and t.lower() not in types_keeping_enums for t in types)
        case _:
            return False


def _build_drops_untyped_enum(node: Mapping[str, JsonValue]) -> bool:
    return (
        "type" not in node
        and _KEYWORDS_BESIDE_AN_ENUM_THE_BUILD_MAY_KEEP.isdisjoint(node)
        and not _is_untyped_string_enum(node)
    )


def _types_holding(value: JsonValue) -> tuple[str, ...]:
    return ("null",) if value is None else tuple(t for t in _ENUM_VALUE_TYPES if _json_type_holds(t, value))


def _enum_holding_the_same_types(values: JsonValue) -> JsonValue:
    if not isinstance(values, list):
        return values
    earliest: Final = dict(zip(map(_types_holding, reversed(values)), reversed(tuple(enumerate(values)))))
    return [value for _, value in sorted(earliest.values(), key=lambda indexed: indexed[0])]


def _gemini_receives(keyword: object, node: Mapping[str, JsonValue], types_keeping_enums: AbstractSet[str]) -> bool:
    match keyword:
        case "enum":
            return not (
                _build_drops_enum(node, types_keeping_enums) or _build_drops_listed_enum(node, types_keeping_enums)
            )
        case str() if keyword in _KEYWORDS_AN_ENUM_NODE_READS:
            return "enum" in node
        case str():
            return keyword in _KEYWORDS_THE_BUILD_READS
        case _:
            return False


def _subschemas_gemini_receives(
    keyword: str, value: JsonValue, types_keeping_enums: AbstractSet[str], depth: int
) -> JsonValue:
    match keyword, value:
        case "properties", dict() as properties:
            return {
                name: _schema_gemini_receives(subschema, types_keeping_enums, depth + 1)
                for name, subschema in properties.items()
            }
        case "items", dict() as items:
            return _schema_gemini_receives(items, types_keeping_enums, depth + 1)
        case "anyOf" | "oneOf" | "allOf", list() as branches:
            return [_schema_gemini_receives(branch, types_keeping_enums, depth + 1) for branch in branches]
        case _:
            return value


def _node_gemini_receives(
    node: Mapping[str, JsonValue], types_keeping_enums: AbstractSet[str], depth: int = 0
) -> dict[str, JsonValue]:
    if _is_typed_union(node):
        return dict(node)
    received: Final = {
        keyword: value for keyword, value in node.items() if _gemini_receives(keyword, node, types_keeping_enums)
    }
    kept: Final = (
        {keyword: received.get(keyword) for keyword in node}
        if _is_vacuous(received) and not _is_vacuous(node)
        else received
    )
    return {
        keyword: _enum_holding_the_same_types(value)
        if keyword == "enum" and _build_drops_untyped_enum(node)
        else _subschemas_gemini_receives(keyword, value, types_keeping_enums, depth)
        for keyword, value in kept.items()
    }


def _schema_gemini_receives(schema: JsonValue, types_keeping_enums: AbstractSet[str], depth: int = 0) -> JsonValue:
    if depth > DEFAULT_MAX_RECURSE_DEPTH or not isinstance(schema, dict):
        return schema
    return _node_gemini_receives(schema, types_keeping_enums, depth)


def _keyword_sends_a_ref_as_written(keyword: str, value: JsonValue, depth: int) -> bool:
    match keyword, value:
        case "properties", dict() as properties:
            return any(_sends_a_ref_as_written(subschema, depth + 1) for subschema in properties.values())
        case "items", dict() as items:
            return _sends_a_ref_as_written(items, depth + 1)
        case "anyOf", list() as branches:
            return any(_sends_a_ref_as_written(branch, depth + 1) for branch in branches)
        case _:
            return keyword in _GEMINI_SCHEMA_FIELDS and has_ref(value)


def _sends_a_ref_as_written(schema: JsonValue, depth: int = 0) -> bool:
    if not isinstance(schema, dict):
        return False
    return depth > DEFAULT_MAX_RECURSE_DEPTH or any(
        _keyword_sends_a_ref_as_written(keyword, value, depth) for keyword, value in schema.items()
    )


def _const_as_declared(value: JsonValue, declared_type: JsonValue) -> JsonValue:
    match value:
        case float() if value.is_integer() and not _declared_type_holds(declared_type, "number"):
            return int(value)
        case _:
            return value


def _branch_holds(branch: JsonValue, const: JsonValue) -> bool:
    if not isinstance(branch, dict):
        return True
    if "$ref" in branch or ("const" in branch and branch["const"] != const):
        return False
    declared_type: Final = branch.get("type")
    json_type: Final = _pinnable_type_of(_const_as_declared(const, declared_type))
    return json_type is not None and _declared_type_holds(declared_type, json_type)


def _union_keyword(schema: Mapping[str, JsonValue]) -> Literal["anyOf", "oneOf"]:
    return "anyOf" if "anyOf" in schema else "oneOf"


def _push_const_into_branches(schema: JsonValue) -> None:
    if not isinstance(schema, dict) or _pinnable_type_of(schema.get("const")) is None:
        return
    keyword: Final = _union_keyword(schema)
    branches: Final = schema.get(keyword)
    if not isinstance(branches, list):
        return
    const: Final = schema["const"]
    holding: Final = tuple(branch for branch in branches if _branch_holds(branch, const))
    if not holding:
        return
    del schema["const"]  # rebind-ok: the schema builders edit their own copy in place
    schema[keyword] = [  # rebind-ok: the schema builders edit their own copy in place
        {**branch, "const": const} if isinstance(branch, dict) else branch for branch in holding
    ]


def _pin_scalar_consts(schema: JsonValue, *, pins_empty_string: bool, depth: int = 0) -> None:
    if depth > DEFAULT_MAX_RECURSE_DEPTH or not isinstance(schema, dict):
        return
    _push_const_into_branches(schema)
    declared_type: Final = schema.get("type")
    const: Final = _const_as_declared(schema.get("const"), declared_type)
    unresolved: Final = _is_union(schema) or "$ref" in schema
    unpinned_empty_string: Final = const == "" and not pins_empty_string
    json_type: Final = None if unresolved or unpinned_empty_string else _pinnable_type_of(const)
    if json_type is not None and _declared_type_holds(declared_type, json_type):
        del schema["const"]  # rebind-ok: the schema builders edit their own copy in place
        schema["enum"] = [const]  # rebind-ok: the schema builders edit their own copy in place
        schema["type"] = declared_type if isinstance(declared_type, str) else json_type  # rebind-ok: same copy
    if unpinned_empty_string and declared_type is None and not unresolved:
        schema["type"] = "string"  # rebind-ok: the schema builders edit their own copy in place
    for subschema in chain.from_iterable(starmap(_subschemas, schema.items())):
        _pin_scalar_consts(subschema, pins_empty_string=pins_empty_string, depth=depth + 1)


def _is_not_forbidden(subschema: JsonValue) -> bool:
    return subschema is not False


def _any_value_as_empty_schema(subschema: JsonValue) -> JsonValue:
    return {} if subschema is True else subschema


def _without_names(names: JsonValue, dropped: frozenset[str]) -> JsonValue:
    if not isinstance(names, list):
        return names
    return [name for name in names if not (isinstance(name, str) and name in dropped)]


def _boolean_free_properties(schema: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    properties: Final = schema.get("properties")
    if not isinstance(properties, dict):
        return {}
    forbidden: Final = frozenset(name for name, subschema in properties.items() if subschema is False)
    kept: Final = {
        name: _any_value_as_empty_schema(subschema)
        for name, subschema in properties.items()
        if _is_not_forbidden(subschema)
    }
    names: Final = {
        keyword: _without_names(schema[keyword], forbidden)
        for keyword in ("required", "propertyOrdering")
        if forbidden and keyword in schema
    }
    return {**names, "properties": kept}


def _boolean_free_branches(schema: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {
        keyword: [_any_value_as_empty_schema(branch) for branch in filter(_is_not_forbidden, branches)]
        for keyword in ("anyOf", "oneOf")
        if isinstance(branches := schema.get(keyword), list) and any(isinstance(branch, bool) for branch in branches)
    }


def _replace_boolean_subschemas(schema: JsonValue, depth: int = 0) -> None:
    if depth > DEFAULT_MAX_RECURSE_DEPTH or not isinstance(schema, dict):
        return
    replaced: Final = {
        **_boolean_free_properties(schema),
        **({"items": {}} if isinstance(schema.get("items"), bool) else {}),
        **_boolean_free_branches(schema),
    }
    for keyword, value in replaced.items():
        if value == [] and keyword in ("anyOf", "oneOf"):
            del schema[keyword]  # rebind-ok: the schema builders edit their own copy in place
        else:
            schema[keyword] = value  # rebind-ok: the schema builders edit their own copy in place
    for subschema in chain.from_iterable(starmap(_subschemas, schema.items())):
        _replace_boolean_subschemas(subschema, depth + 1)


def build_vertex_schema(
    parameters: dict,
    add_property_ordering: bool = False,
    send_integer_enums: bool = False,
    pin_consts: bool = True,
) -> dict[str, object]:
    """
    This is a modified version of https://github.com/google-gemini/generative-ai-python/blob/8f77cc6ac99937cd3a81299ecf79608b91b06bbb/google/generativeai/types/content_types.py#L419

    Updates the input parameters, removing extraneous fields, adjusting types, unwinding $defs, and adding propertyOrdering if specified, returning the updated parameters.

    Parameters:
        parameters: dict - the json schema to build from
        add_property_ordering: bool - whether to add propertyOrdering to the schema. This is only applicable to schemas for structured outputs. See
          set_schema_property_ordering for more details.
        send_integer_enums: bool - whether to send integer enums with string values instead of removing them
        pin_consts: bool - whether to send each scalar `const` as a one-value enum, since Gemini ignores `const`
    Returns:
        dict - the built schema, leaving `parameters` unchanged
    """
    return with_merges_that_fit(
        lambda may_copy_enums: build_vertex_schema_within(
            deepcopy(parameters),
            AnyOfMergeBudget(may_copy_enums=may_copy_enums),
            schema_name="the response schema",
            add_property_ordering=add_property_ordering,
            send_integer_enums=send_integer_enums,
            pin_consts=pin_consts,
        )
    )


def build_vertex_schema_within(
    parameters: dict[str, object],
    merge_budget: AnyOfMergeBudget,
    add_property_ordering: bool = False,
    send_integer_enums: bool = False,
    pin_consts: bool = True,
    *,
    schema_name: str,
) -> tuple[dict[str, object], AnyOfMergeBudget]:
    schema: Final = cast("dict[str, JsonValue]", parameters)  # cast-ok: tool and response schemas are JSON request data
    inlines_refs: Final = _may_hold_a_ref(schema)
    defs: Final = _root_defs(schema)
    schema.pop("$defs", None)
    schema.pop("definitions", None)
    body, defs_to_inline = (
        (schema, defs)
        if not inlines_refs
        else (schema, defs_with_alias_chains_shortened(schema, defs))
        if _gemini_receives_every_part(schema, defs)
        else _schema_parts_to_inline_within(
            schema, defs, merge_budget.inlined_defs_bytes_left, sends_integer_enums=send_integer_enums
        )[:2]
    )
    # Expand $ref references in parameters using the definitions
    # Note: We don't pre-flatten defs as that causes exponential memory growth
    # with circular references (see issue #19098). unpack_defs handles nested
    # refs recursively and correctly detects/skips circular references.
    try:
        inlined_bytes: Final = (
            unpack_defs(
                body,
                defs_to_inline,
                max_inlined_bytes=merge_budget.inlined_defs_bytes_left,
                estimate_bytes=estimate_sent_json_bytes,
            )
            if inlines_refs
            else 0
        )
    except DefsInliningBudgetExceededError as error:
        raise _defs_past_shared_limit_error(
            schema_name, after_earlier_tools=merge_budget.inlined_defs_bytes_left < DEFS_MAX_INLINED_BYTES
        ) from error
    _replace_boolean_subschemas(body)
    if pin_consts:
        _pin_scalar_consts(body, pins_empty_string=False)

    converted, budget_left = _convert_schema_types(
        body,
        replace(merge_budget, inlined_defs_bytes_left=merge_budget.inlined_defs_bytes_left - inlined_bytes),
    )
    converted_parameters: Final = dict(converted)

    # 5. Nullable fields:
    #     * https://github.com/pydantic/pydantic/issues/1270
    #     * https://stackoverflow.com/a/58841311
    #     * https://github.com/pydantic/pydantic/discussions/4872
    convert_anyof_null_to_nullable(converted_parameters)

    # Handle empty strings in enum values - Gemini doesn't accept empty strings in enums
    _fix_enum_empty_strings(converted_parameters)

    # Remove enums for non-string typed fields (Gemini requires enum only on strings)
    _fix_enum_types(converted_parameters, send_integer_enums=send_integer_enums)

    # Handle empty items objects
    process_items(converted_parameters)
    add_object_type(converted_parameters)
    # Postprocessing
    # Filter out fields that don't exist in Schema

    filtered: Final = filter_schema_fields(converted_parameters, _GEMINI_SCHEMA_FIELDS)

    if add_property_ordering:
        set_schema_property_ordering(filtered)

    return filtered, budget_left


_build_vertex_schema = build_vertex_schema

_VERTEX_PARAMETERS_UNSUPPORTED_ROOT_KEYWORDS: Final = ("anyOf", "oneOf", "allOf")
_ROOT_DEFS_REF_PREFIX: Final = "#/$defs/"
_JSON_SCHEMA: Final = TypeAdapter(Mapping[str, JsonValue])


def _is_absent_or_object_type(schema_type: object) -> bool:
    match schema_type:
        case None:
            return True
        case str():
            return schema_type.lower() == "object"
        case [str() as only_type]:
            return only_type.lower() == "object"
        case _:
            return False


def _root_cannot_be_vertex_parameters(root: Mapping[str, object]) -> bool:
    return any(
        keyword in root for keyword in _VERTEX_PARAMETERS_UNSUPPORTED_ROOT_KEYWORDS
    ) or not _is_absent_or_object_type(root.get("type"))


def _root_ref_def_name(schema: Mapping[str, JsonValue], def_names: Mapping[str, str]) -> str | None:
    match schema.get("$ref"):
        case str() as ref if ref.startswith(_ROOT_DEFS_REF_PREFIX):
            return def_names.get(ref.removeprefix(_ROOT_DEFS_REF_PREFIX))
        case _:
            return None


def _root_ref_chain(
    schema: Mapping[str, JsonValue], defs: Mapping[str, JsonValue]
) -> tuple[Mapping[str, JsonValue], ...] | None:
    object_defs: Final = MappingProxyType({name: value for name, value in defs.items() if isinstance(value, dict)})
    def_names: Final = MappingProxyType({name: name for name in object_defs})
    next_names: Final = ((name, _root_ref_def_name(value, def_names)) for name, value in object_defs.items())
    next_def: Final = MappingProxyType({name: target for name, target in next_names if target is not None})
    first: Final = _root_ref_def_name(schema, def_names)
    if first is None:
        return (schema,)
    names: Final = tuple(accumulate(range(len(next_def)), lambda name, _: next_def.get(name, name), initial=first))
    return None if names[-1] in next_def else (schema, *(object_defs[name] for name in frozenset(names)))


def needs_parameters_json_schema(parameters: Mapping[str, JsonValue]) -> bool:
    defs: Final = parameters.get("$defs")
    chain: Final = _root_ref_chain(parameters, defs if isinstance(defs, dict) else {})
    return chain is not None and any(_root_cannot_be_vertex_parameters(schema) for schema in chain)


def _is_union(schema: Mapping[str, JsonValue]) -> bool:
    return "anyOf" in schema or "oneOf" in schema


def has_bare_root_union(json_schema: Mapping[str, JsonValue]) -> bool:
    defs: Final = json_schema.get("$defs")
    chain: Final = _root_ref_chain(json_schema, defs if isinstance(defs, dict) else {}) or (json_schema,)
    return any(map(_is_union, chain)) and not any("properties" in schema for schema in chain)


_FORCING_MODES: Final = frozenset({"ANY", "VALIDATED"})


def _forces(function_calling_config: JsonValue, name: JsonValue) -> bool:
    match function_calling_config:
        case {"mode": str() as mode, "allowed_function_names": [*names]} | {
            "mode": str() as mode,
            "allowedFunctionNames": [*names],
        } if mode.upper() in _FORCING_MODES:
            return name in names
        case {"mode": str() as mode} if mode.upper() in _FORCING_MODES:
            return True
        case _:
            return False


def _vertex_parameters(
    json_schema: Mapping[str, JsonValue], schema_name: str, send_integer_enums: bool, merge_budget: AnyOfMergeBudget
) -> tuple[Mapping[str, JsonValue], AnyOfMergeBudget]:
    stripped: Final = remove_strict_from_schema(remove_additional_properties(deepcopy(dict(json_schema))))
    built, budget_left = build_vertex_schema_within(
        {**stripped}, merge_budget, send_integer_enums=send_integer_enums, pin_consts=False, schema_name=schema_name
    )
    return _JSON_SCHEMA.validate_python(built), budget_left


def _declaration_for(
    declaration: JsonValue,
    function_calling_config: JsonValue,
    send_integer_enums: bool,
    merge_budget: AnyOfMergeBudget,
) -> tuple[JsonValue, AnyOfMergeBudget]:
    if not isinstance(declaration, dict):
        return declaration, merge_budget
    json_schema: Final = declaration.get("parametersJsonSchema")
    if not isinstance(json_schema, dict) or not has_bare_root_union(json_schema):
        return declaration, merge_budget
    if not _forces(function_calling_config, declaration.get("name")):
        return declaration, merge_budget
    kept: Final = {key: value for key, value in declaration.items() if key != "parametersJsonSchema"}
    parameters, budget_left = _vertex_parameters(
        json_schema, f"tool '{declaration.get('name')}'", send_integer_enums, merge_budget
    )
    return {**kept, "parameters": dict(parameters)}, budget_left


def _tool_for(
    tool: JsonValue, function_calling_config: JsonValue, send_integer_enums: bool, merge_budget: AnyOfMergeBudget
) -> tuple[JsonValue, AnyOfMergeBudget]:
    declarations: Final = tool.get("function_declarations") if isinstance(tool, dict) else None
    if not isinstance(tool, dict) or not isinstance(declarations, list):
        return tool, merge_budget
    converted: Final = tuple(
        accumulate(
            declarations,
            lambda done, item: _declaration_for(item, function_calling_config, send_integer_enums, done[1]),
            initial=(tool, merge_budget),
        )
    )
    return {**tool, "function_declarations": [declaration for declaration, _ in converted[1:]]}, converted[-1][1]


def _with_forced_bare_root_unions_within(
    tools: JsonValue, tool_config: JsonValue, send_integer_enums: bool, may_copy_enums: bool
) -> tuple[JsonValue, AnyOfMergeBudget]:
    merge_budget: Final = AnyOfMergeBudget(may_copy_enums=may_copy_enums)
    match tool_config:
        case {"functionCallingConfig": function_calling_config} | {
            "function_calling_config": function_calling_config
        } if isinstance(tools, list):
            converted: Final = tuple(
                accumulate(
                    tools,
                    lambda done, tool: _tool_for(tool, function_calling_config, send_integer_enums, done[1]),
                    initial=(tools, merge_budget),
                )
            )
            return [tool for tool, _ in converted[1:]], converted[-1][1]
        case _:
            return tools, merge_budget


def with_forced_bare_root_unions_on_parameters(
    tools: JsonValue, tool_config: JsonValue, send_integer_enums: bool
) -> JsonValue:
    return with_merges_that_fit(partial(_with_forced_bare_root_unions_within, tools, tool_config, send_integer_enums))


def parameters_json_schema_for(
    parameters: Mapping[str, object], pin_consts: bool = True
) -> Mapping[str, JsonValue] | None:
    if "$ref" not in parameters and not _root_cannot_be_vertex_parameters(parameters):
        return None
    json_schema: Final = _JSON_SCHEMA.validate_python(to_jsonable_python(parameters))
    if not needs_parameters_json_schema(json_schema):
        return None
    pinned: Final = dict(json_schema)
    if pin_consts:
        _pin_scalar_consts(pinned, pins_empty_string=True)
    return pinned


def build_json_schema(parameters: Mapping[str, object], pin_consts: bool = True) -> dict[str, object]:
    """
    Build a JSON Schema for use with Gemini's responseJsonSchema parameter.

    Unlike _build_vertex_schema (used for responseSchema), this function:
    - Does NOT convert types to uppercase (keeps standard JSON Schema format)
    - Does NOT add propertyOrdering
    - Does NOT filter fields (allows additionalProperties)
    - Preserves $defs/$ref (Gemini 2.0+ supports JSON Schema references natively)

    Parameters:
        parameters: Mapping - the JSON schema to process, left unchanged

    Returns:
        dict - the processed schema in standard JSON Schema format
    """
    # The OpenAPI-specific fixes (unpack_defs, add_object_type, convert_anyof, etc.)
    # are only required for responseSchema (Gemini 1.5) and can break valid
    # JSON Schema by adding conflicting fields to $ref nodes.
    # See: https://blog.google/technology/developers/gemini-api-structured-outputs/
    raise_if_defs_expand_past_the_limit(parameters, "the response schema")
    schema: Final = deepcopy(dict(parameters))
    if pin_consts:
        _pin_scalar_consts(
            cast(JsonValue, schema),  # cast-ok: response schemas are JSON request data
            pins_empty_string=True,
        )
    return schema


_build_json_schema = build_json_schema


def _filter_anyof_fields(schema_dict: dict[str, object]) -> dict[str, object]:
    """
    When anyof is present, only keep the anyof field and its contents - otherwise VertexAI will throw an error - https://github.com/BerriAI/litellm/issues/11164
    Filter out other fields in the same dict.

    E.g. {"anyOf": [{"type": "string"}, {"type": "null"}], "default": "test"} -> {"anyOf": [{"type": "string"}, {"type": "null"}]}

    Case 2: If additional metadata is present, try to keep it
    E.g. {"anyOf": [{"type": "string"}, {"type": "null"}], "default": "test", "title": "test"} -> {"anyOf": [{"type": "string", "title": "test"}, {"type": "null", "title": "test"}]}
    """
    title: Final = schema_dict.get("title", None)
    description: Final = schema_dict.get("description", None)

    if isinstance(schema_dict, dict) and schema_dict.get("anyOf"):
        any_of: Final = schema_dict["anyOf"]
        if (title or description) and isinstance(any_of, list) and all(isinstance(item, dict) for item in any_of):
            for item in any_of:
                if title:
                    item["title"] = title
                if description:
                    item["description"] = description
        return {"anyOf": any_of}
    return schema_dict


def process_items(schema: object, depth: int = 0):
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(
            f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting."
        )
    if isinstance(schema, dict):
        # Vertex requires `items` whenever `type == "array"` (even inside anyOf).
        # Normalize: empty `items: {}` and missing-items both become {"type": "object"}.
        type_val: Final = schema.get("type")
        if (
            (
                isinstance(type_val, str)
                and type_val.lower() == "array"
                and ("items" not in schema or schema.get("items") == {})
            )
            or schema.get("type") == "array"
            and "items" not in schema
        ):
            schema["items"] = {"type": "object"}
        for key, value in schema.items():
            if isinstance(value, dict):
                process_items(value, depth + 1)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        process_items(item, depth + 1)


def set_schema_property_ordering(schema: dict[str, object], depth: int = 0) -> dict[str, object]:
    """
    vertex ai and generativeai apis order output of fields alphabetically, unless you specify the order.
    python dicts retain order, so we just use that. Note that this field only applies to structured outputs, and not tools.
    Function tools are not afflicted by the same alphabetical ordering issue, (the order of keys returned seems to be arbitrary, up to the model)
    https://cloud.google.com/vertex-ai/docs/reference/rest/v1/projects.locations.cachedContents#Schema.FIELDS.property_ordering

    Args:
        schema: The schema dictionary to process
        depth: Current recursion depth to prevent infinite loops
    """
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(
            f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting."
        )

    if "properties" in schema and isinstance(schema["properties"], dict):
        # retain propertyOrdering as an escape hatch if user already specifies it
        if "propertyOrdering" not in schema:
            schema["propertyOrdering"] = [k for k, v in schema["properties"].items()]
        for v in schema["properties"].values():
            if isinstance(v, dict):
                set_schema_property_ordering(cast("dict[str, object]", v), depth + 1)  # cast-ok: JSON Schema child
    items: Final = schema.get("items")
    if isinstance(items, dict):
        set_schema_property_ordering(cast("dict[str, object]", items), depth + 1)  # cast-ok: JSON Schema child
    return schema


def filter_schema_fields(
    schema_dict: dict[str, object], valid_fields: AbstractSet[str], processed: set[int] | None = None
) -> dict[str, object]:
    """
    Recursively filter a schema dictionary to keep only valid fields.
    """
    if processed is None:
        processed = set()

    # Handle circular references
    schema_id: Final = id(schema_dict)
    if schema_id in processed:
        return schema_dict
    processed.add(schema_id)

    if not isinstance(schema_dict, dict):
        return schema_dict

    result: Final[dict[str, object]] = {}
    schema_dict = _filter_anyof_fields(schema_dict)
    for key, value in schema_dict.items():
        if key not in valid_fields:
            continue

        if key == "properties" and isinstance(value, dict):
            result[key] = {k: filter_schema_fields(v, valid_fields, processed) for k, v in value.items()}
        elif key == "format":
            if value in {"enum", "date-time"}:
                result[key] = value
            else:
                continue
        elif key == "items" and isinstance(value, dict):
            result[key] = filter_schema_fields(value, valid_fields, processed)
        elif key == "anyOf" and isinstance(value, list):
            result[key] = _distinct_branches(filter_schema_fields(item, valid_fields, processed) for item in value)
        else:
            result[key] = value

    return result


def _distinct_branches(branches: Iterable[object]) -> Sequence[object]:
    return list({json.dumps(branch, skipkeys=True, default=str): branch for branch in branches}.values())


def convert_anyof_null_to_nullable(schema, depth: int = 0):
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(
            f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting."
        )
    """ Converts null objects within anyOf by removing them and adding nullable to all remaining objects """
    anyof: Final = schema.get("anyOf", None)
    if isinstance(anyof, list):
        non_null_branches: Final = [
            atype for atype in anyof if not (isinstance(atype, dict) and atype.get("type") == "null")
        ]
        contains_null: Final = len(non_null_branches) < len(anyof)
        anyof[:] = non_null_branches or anyof[:1]
        for atype in anyof:
            if not isinstance(atype, dict):
                continue
            if not atype:
                atype["type"] = "object"
            if contains_null:
                # set all types to nullable following guidance found here: https://cloud.google.com/vertex-ai/generative-ai/docs/samples/generativeaionvertexai-gemini-controlled-generation-response-schema-3#generativeaionvertexai_gemini_controlled_generation_response_schema_3-python
                # Empty `items: {}` on array branches is left in place; downstream
                # process_items() converts it to {"type": "object"}, which Vertex
                # requires whenever type == "array" (even inside anyOf).
                atype["nullable"] = True
            convert_anyof_null_to_nullable(atype, depth=depth + 1)

    properties: Final = schema.get("properties", None)
    if properties is not None:
        for value in properties.values():
            convert_anyof_null_to_nullable(value, depth=depth + 1)

    items: Final = schema.get("items", None)
    if items is not None:
        convert_anyof_null_to_nullable(items, depth=depth + 1)


def add_object_type(schema):
    # Gemini requires all function parameters to be type OBJECT
    # Handle case where schema has no properties and no type (e.g. tools with no arguments)
    if "type" not in schema and "anyOf" not in schema and "oneOf" not in schema and "allOf" not in schema:
        schema["type"] = _pinnable_type_of(schema.get("const")) or "object"

    properties: Final = schema.get("properties", None)
    if properties is not None:
        if "required" in schema and schema["required"] is None:
            schema.pop("required", None)
        # Gemini doesn't accept empty properties for object types
        # If properties is empty, remove it but keep type as object
        if not properties:
            schema.pop("properties", None)
            schema.pop("required", None)
            schema["type"] = "object"
        else:
            schema["type"] = "object"
            for name, value in properties.items():
                add_object_type(value)

    items: Final = schema.get("items", None)
    if items is not None:
        add_object_type(items)

    for key in ["anyOf", "oneOf", "allOf"]:
        values = schema.get(key, None)
        if values is not None and isinstance(values, list):
            for value in values:
                if isinstance(value, dict):
                    add_object_type(value)


def strip_field(schema, field_name: str):
    schema.pop(field_name, None)

    properties: Final = schema.get("properties", None)
    if properties is not None:
        for name, value in properties.items():
            strip_field(value, field_name)

    items: Final = schema.get("items", None)
    if items is not None:
        strip_field(items, field_name)


_VERTEX_DATETIME_FRACTION: Final = re.compile(r"\.\d+(?=Z$)", re.IGNORECASE)


def convert_vertex_datetime_to_openai_datetime(vertex_datetime: str) -> int:
    """
    Converts a Vertex AI / GCS RFC 3339 UTC timestamp to Unix epoch seconds

    vertex_datetime: str = "2024-12-04T21:53:12.120184Z"
    returns: int = 1733349192
    """
    whole_seconds: Final = _VERTEX_DATETIME_FRACTION.sub("", vertex_datetime)
    dt: Final = datetime.strptime(whole_seconds, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


_convert_vertex_datetime_to_openai_datetime = convert_vertex_datetime_to_openai_datetime


_OBJECT_AND_ARRAY_FIELDS: Final = frozenset(
    {
        "properties",
        "required",
        "additionalProperties",
        "items",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    }
)


def _dict_field(schema: Mapping[str, object], field: str) -> Mapping[str, object]:
    value: Final = schema.get(field)
    return cast("Mapping[str, object]", value) if isinstance(value, dict) else {}  # cast-ok: a JSON Schema object


def _list_field(schema: Mapping[str, object], field: str) -> Sequence[object]:
    value: Final = schema.get(field)
    return cast("Sequence[object]", value) if isinstance(value, list) else ()  # cast-ok: a JSON Schema array


def _fields_for_anyof_branches(node: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: value
        for key, value in node.items()
        if key not in _OBJECT_AND_ARRAY_FIELDS and key not in ("type", "anyOf")
    }


_ANNOTATION_FIELDS: Final = frozenset(
    {"description", "title", "examples", "default", "$comment", "deprecated", "readOnly", "writeOnly"}
)


def _is_vacuous(branch: object) -> bool:
    return branch is True or (
        isinstance(branch, dict)
        and _ANNOTATION_FIELDS.issuperset(cast("Mapping[str, object]", branch))  # cast-ok: a JSON Schema object
    )


def _is_null_branch(branch: object) -> bool:
    return (
        isinstance(branch, dict)
        and cast("Mapping[str, object]", branch).get("type") == "null"  # cast-ok: a JSON Schema object
    )


def _narrowed_schema(parent: object, branch: object, depth: int = 0) -> object:
    if depth > DEFAULT_MAX_RECURSE_DEPTH or not isinstance(parent, dict) or not isinstance(branch, dict):
        return branch
    parent_schema: Final = cast("Mapping[str, object]", parent)  # cast-ok: a JSON Schema object
    branch_schema: Final = cast("Mapping[str, object]", branch)  # cast-ok: a JSON Schema object
    parent_properties: Final = _dict_field(parent_schema, "properties")
    properties: Final = {
        **parent_properties,
        **{
            name: _narrowed_schema(parent_properties.get(name), value, depth + 1)
            for name, value in _dict_field(branch_schema, "properties").items()
        },
    }
    narrowed: Final = {
        **parent_schema,
        **branch_schema,
        "properties": properties,
        "required": [
            name
            for name in dict.fromkeys(
                (*_list_field(parent_schema, "required"), *_list_field(branch_schema, "required"))
            )
            if name in properties
        ],
        **(
            {"items": _narrowed_schema(parent_schema.get("items"), branch_schema["items"], depth + 1)}
            if "items" in branch_schema
            else {}
        ),
    }
    return {key: value for key, value in narrowed.items() if value or key not in ("properties", "required")}


def _json_type_holds(json_type: str, value: object) -> bool:
    match value:
        case bool():
            return json_type == "boolean"
        case int():
            return json_type in ("integer", "number")
        case float():
            return json_type == "number" or (json_type == "integer" and value.is_integer())
        case str():
            return json_type == "string"
        case _:
            return False


def _branch_of_type(
    type_branch: Mapping[str, object], branch: Mapping[str, object], json_type: str
) -> Mapping[str, object] | None:
    fields: Final = {
        key: value
        for key, value in branch.items()
        if json_type in ("object", "array") or key not in _OBJECT_AND_ARRAY_FIELDS
    }
    narrowed: Final = cast("Mapping[str, object]", _narrowed_schema(type_branch, fields))  # cast-ok: both are dicts
    const: Final = narrowed.get("const")
    if isinstance(const, (bool, int, float, str)) and not _json_type_holds(json_type, const):
        return None
    enum: Final = narrowed.get("enum")
    if not isinstance(enum, list) or json_type not in ("boolean", "integer", "number", "string"):
        return {**narrowed, "type": json_type}
    held: Final = [value for value in _list_field(narrowed, "enum") if _json_type_holds(json_type, value)]
    return {**narrowed, "type": json_type, "enum": held} if held else None


def _branch_types(branch: Mapping[str, object]) -> tuple[str, ...]:
    branch_type: Final = branch.get("type")
    if isinstance(branch_type, str):
        return (branch_type,)
    return tuple(item for item in _list_field(branch, "type") if isinstance(item, str))


def _merged_type(branch_types: Sequence[str], listed_type: str) -> str | None:
    if not branch_types or listed_type in branch_types:
        return listed_type
    if listed_type in ("integer", "number") and not {"integer", "number"}.isdisjoint(branch_types):
        return "integer"
    return None


def _branches_for_types(branch: object, type_branches: Sequence[Mapping[str, object]]) -> Sequence[object]:
    if not isinstance(branch, dict):
        return ()
    typed_branch: Final = cast("Mapping[str, object]", branch)  # cast-ok: a JSON Schema object
    branch_types: Final = _branch_types(typed_branch)
    candidates: Final = (
        _branch_of_type(type_branch, typed_branch, json_type)
        for type_branch in type_branches
        if (json_type := _merged_type(branch_types, str(type_branch["type"]))) is not None
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


_END_OF_BRANCHES: Final = object()


def _json_bytes(value: object) -> int:
    return len(json.dumps(value, separators=(",", ":"), skipkeys=True, default=str))


def _type_branch(node: Mapping[str, object], json_type: str) -> Mapping[str, object]:
    if json_type in ("object", "array"):
        return {
            "type": json_type,
            **{key: value for key, value in node.items() if key in _OBJECT_AND_ARRAY_FIELDS},
        }
    if json_type == "integer" and isinstance(node.get("enum"), list):
        return {"type": json_type, "enum": [value for value in _list_field(node, "enum") if value is not None]}
    return {"type": json_type}


def _detached(type_branch: Mapping[str, object]) -> Mapping[str, object]:
    return deepcopy(type_branch) if type_branch["type"] in ("object", "array") else type_branch


def _without_enum(schema: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in schema.items() if key != "enum"}


def _add_branch_bytes(total: tuple[object, int], new: tuple[object, int]) -> tuple[object, int]:
    return new[0], total[1] + new[1]


def _within_bytes(branches: Iterable[object], max_bytes: int) -> tuple[Sequence[object], int] | None:
    running_totals: Final = accumulate(((branch, _json_bytes(branch)) for branch in branches), _add_branch_bytes)
    kept: Final = tuple(takewhile(lambda item: item[1] <= max_bytes, chain(running_totals, ((_END_OF_BRANCHES, 0),))))
    if not kept or kept[-1][0] is not _END_OF_BRANCHES:
        return None
    built: Final = kept[:-1]
    return tuple(branch for branch, _ in built), built[-1][1] if built else 0


def _enum_bytes_within(schemas: Sequence[object]) -> int:
    return sum(map(_enum_bytes, _json_nodes(cast(JsonValue, list(schemas)))))  # cast-ok: JSON Schema branches


def _merged_branches(
    node: Mapping[str, object],
    type_branches: Sequence[Mapping[str, object]],
    existing_branches: Sequence[object],
    budget: AnyOfMergeBudget,
) -> tuple[Sequence[object], int, bool] | None:
    parent_fields: Final = _fields_for_anyof_branches(node)
    with_parent_fields: Final = tuple({**_without_enum(parent_fields), **type_branch} for type_branch in type_branches)
    branches: Final = (dict[str, object](),) if any(map(_is_vacuous, existing_branches)) else existing_branches
    todays_branches: Final = type_branches if len(type_branches) > 1 else existing_branches
    todays_bytes: Final = _json_bytes(todays_branches)
    built: Final = _within_bytes(
        chain.from_iterable(_branches_for_types(branch, with_parent_fields) for branch in branches),
        todays_bytes + budget.bytes_left,
    )
    if built is None:
        return None
    merged, merged_bytes = built
    adds_enum_bytes: Final = _enum_bytes_within(merged) > _enum_bytes_within(todays_branches)
    if adds_enum_bytes and not budget.may_copy_enums:
        return (), 0, False
    return tuple(map(deepcopy, merged)), max(merged_bytes - todays_bytes, 0), adds_enum_bytes


def _convert_schema_types(
    schema: Mapping[str, object], budget: AnyOfMergeBudget = _FULL_MERGE_BUDGET
) -> tuple[Mapping[str, object], AnyOfMergeBudget]:
    """
    Convert type arrays and lowercase types for Vertex AI compatibility.

    Transforms OpenAI-style schemas to Vertex AI format by converting type arrays
    like ["string", "number"] to anyOf format and converting all types to uppercase.
    """
    converted, budget_left = _converted_node(schema, 0, budget)
    if budget_left.skipped_a_merge and not budget.skipped_a_merge:
        verbose_logger.warning(
            "Vertex AI: left some anyOf branches next to a type unmerged, "
            "since merging them would send over %s more bytes of tool schema in this request than before",
            MAX_ANYOF_MERGE_GROWTH_BYTES,
        )
    return converted, budget_left


def _convert_schema_types_within(
    schema: object, depth: int, budget: AnyOfMergeBudget
) -> tuple[object, AnyOfMergeBudget]:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        raise ValueError(
            f"Max depth of {DEFAULT_MAX_RECURSE_DEPTH} exceeded while processing schema. Please check the schema for excessive nesting."
        )
    if not isinstance(schema, dict):
        return schema, budget
    return _converted_node(cast("dict[str, object]", schema), depth, budget)  # cast-ok: a JSON Schema object


def _converted_children(
    children: Collection[object], depth: int, budget: AnyOfMergeBudget
) -> tuple[tuple[object, ...], AnyOfMergeBudget]:
    if not children:
        return (), budget
    seed: Final[tuple[object, AnyOfMergeBudget]] = (None, budget)
    steps: Final = tuple(
        accumulate(
            children,
            lambda done, child: _convert_schema_types_within(child, depth + 1, done[1]),
            initial=seed,
        )
    )
    return tuple(converted for converted, _ in steps[1:]), steps[-1][1]


def _converted_node(
    node: Mapping[str, object], depth: int, budget: AnyOfMergeBudget
) -> tuple[Mapping[str, object], AnyOfMergeBudget]:
    type_val: Final = node.get("type")
    type_names: Final = (type_val,) if isinstance(type_val, str) else _list_field(node, "type")
    existing_branches: Final = _list_field(node, "anyOf")
    if len(type_names) <= 1 and not any((existing_branches, "items" in node, _dict_field(node, "properties"))):
        return ({**node, "type": type_names[0]} if type_names else {**node}), budget
    tries_merge: Final = bool(type_names and existing_branches)
    type_branches: Final = (
        tuple(_type_branch(node, t) for t in type_names if isinstance(t, str))
        if tries_merge or len(type_names) > 1
        else ()
    )
    attempt: Final = (
        _merged_branches(node, type_branches, existing_branches, budget)
        if tries_merge and type_branches
        else ((), 0, False)
    )
    merged, growth, adds_enum_bytes = ((), 0, False) if attempt is None else attempt
    merges: Final = not all(map(_is_null_branch, merged))
    new_branches: Final = (
        list(merged) if merges else (list(map(_detached, type_branches)) if len(type_names) > 1 else None)
    )
    drops_object_fields: Final = new_branches is not None and any(t in ("object", "array") for t in type_names)
    reshaped: Final = (
        {
            **{
                key: value
                for key, value in node.items()
                if key != "type" and not (drops_object_fields and key in _OBJECT_AND_ARRAY_FIELDS)
            },
            "anyOf": new_branches,
        }
        if new_branches is not None
        else ({**node, "type": type_names[0]} if type_names else {**node})
    )
    budget_after: Final = (
        replace(budget, skipped_a_merge=True)
        if attempt is None
        else (
            replace(
                budget,
                bytes_left=budget.bytes_left - growth,
                copied_enums=budget.copied_enums or adds_enum_bytes,
            )
            if merges
            else budget
        )
    )
    properties: Final = _dict_field(reshaped, "properties")
    converted_properties, after_properties = _converted_children(properties.values(), depth, budget_after)
    converted_items, after_items = _converted_children(
        (reshaped["items"],) if "items" in reshaped else (), depth, after_properties
    )
    branches: Final = _list_field(reshaped, "anyOf")
    converted_branches, after_branches = _converted_children(branches, depth, after_items)
    return {
        **reshaped,
        **({"properties": dict(zip(properties, converted_properties))} if properties else {}),
        **({"items": converted_items[0]} if converted_items else {}),
        **({"anyOf": list(converted_branches)} if branches else {}),
    }, after_branches


def get_vertex_project_id_from_url(url: str) -> str | None:
    """
    Get the vertex project id from the url

    `https://${LOCATION}-aiplatform.googleapis.com/v1/projects/${PROJECT_ID}/locations/${LOCATION}/publishers/google/models/${MODEL_ID}:streamGenerateContent`
    """
    match: Final = re.search(r"/projects/([^/]+)", url)
    return match.group(1) if match else None


def get_vertex_location_from_url(url: str) -> str | None:
    """
    Get the vertex location from the url

    `https://${LOCATION}-aiplatform.googleapis.com/v1/projects/${PROJECT_ID}/locations/${LOCATION}/publishers/google/models/${MODEL_ID}:streamGenerateContent`
    """
    match: Final = re.search(r"/locations/([^/]+)", url)
    return match.group(1) if match else None


def get_vertex_model_id_from_url(url: str) -> str | None:
    """
    Get the vertex model id from the url

    `https://${LOCATION}-aiplatform.googleapis.com/v1/projects/${PROJECT_ID}/locations/${LOCATION}/publishers/google/models/${MODEL_ID}:streamGenerateContent`
    """
    match: Final = re.search(r"/models/([^:?#]+)", url)
    return match.group(1) if match else None


def replace_project_and_location_in_route(requested_route: str, vertex_project: str, vertex_location: str) -> str:
    """
    Replace project and location values in the route with the provided values
    """
    # Replace project and location values while keeping route structure
    modified_route: Final = re.sub(
        r"/projects/[^/]+/locations/[^/]+/",
        f"/projects/{vertex_project}/locations/{vertex_location}/",
        requested_route,
    )
    return modified_route


def _api_version_for_route(requested_route: str) -> Literal["v1", "v1beta1"]:
    return "v1beta1" if "cachedContent" in requested_route else "v1"


def _with_api_version(requested_route: str) -> str:
    if not requested_route.startswith("/projects/"):
        return requested_route
    return f"/{_api_version_for_route(requested_route)}{requested_route}"


def construct_target_url(
    base_url: str,
    requested_route: str,
    vertex_location: str | None,
    vertex_project: str | None,
) -> httpx.URL:
    """
    Allow user to specify their own project id / location.

    If missing, use defaults

    Handle cachedContent scenario - https://github.com/BerriAI/litellm/issues/5460

    Constructed Url:
    POST https://LOCATION-aiplatform.googleapis.com/{version}/projects/PROJECT_ID/locations/LOCATION/cachedContents
    """

    new_base_url: Final = httpx.URL(base_url)
    if "locations" in requested_route:  # contains the target project id + location
        targeted_route: Final = (
            replace_project_and_location_in_route(requested_route, vertex_project, vertex_location)
            if vertex_project and vertex_location
            else requested_route
        )
        return new_base_url.copy_with(path=_with_api_version(targeted_route))

    """
    - Add endpoint version (e.g. v1beta for cachedContent, v1 for rest)
    - Add default project id
    - Add default location
    """
    vertex_version: Literal["v1", "v1beta1"] = _api_version_for_route(requested_route)

    # Check if the requested route starts with a version
    # e.g. /v1beta1/publishers/google/models/gemini-3-pro-preview:streamGenerateContent
    if requested_route.startswith("/v1/"):
        vertex_version = "v1"
        requested_route = requested_route.replace("/v1/", "/", 1)
    elif requested_route.startswith("/v1beta1/"):
        vertex_version = "v1beta1"
        requested_route = requested_route.replace("/v1beta1/", "/", 1)

    base_requested_route: Final = f"{vertex_version}/projects/{vertex_project}/locations/{vertex_location}"

    updated_requested_route: Final = "/" + base_requested_route + requested_route

    updated_url: Final = new_base_url.copy_with(path=updated_requested_route)
    return updated_url


class VertexAIModelInfo(BaseLLMModelInfo):
    def get_token_counter(self) -> BaseTokenCounter | None:
        """
        Factory method to create a token counter for this provider.

        Returns:
            Optional TokenCounterInterface implementation for this provider,
            or None if token counting is not supported.
        """
        return VertexAITokenCounter()

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        raise NotImplementedError("Vertex AI models are not supported yet")

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        Returns a list of models supported by this provider.
        """
        raise NotImplementedError("Vertex AI models are not supported yet")

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        raise NotImplementedError("Vertex AI models are not supported yet")

    @staticmethod
    def get_api_base(
        api_base: str | None = None,
    ) -> str | None:
        raise NotImplementedError("Vertex AI models are not supported yet")

    @staticmethod
    def get_base_model(model: str) -> str | None:
        """
        Returns the base model name from the given model name.

        Some providers like bedrock - can receive model=`invoke/anthropic.claude-3-opus-20240229-v1:0` or `converse/anthropic.claude-3-opus-20240229-v1:0`
            This function will return `anthropic.claude-3-opus-20240229-v1:0`
        """
        raise NotImplementedError("Vertex AI models are not supported yet")


_COUNT_TOKENS_REQUEST_FIELDS: Final = frozenset({"model", "contents", "system_instruction", "tools"})


class _ForwardedCountTokensParams(TypedDict, total=False, extra_items=object):
    pass


class VertexAITokenCounter(BaseTokenCounter):
    """Token counter implementation for Google AI Studio provider."""

    def should_use_token_counting_api(
        self,
        custom_llm_provider: str | None = None,
    ) -> bool:
        from litellm.types.utils import LlmProviders

        return custom_llm_provider == LlmProviders.VERTEX_AI.value

    async def _translated_claude_request(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, object]] | None,
        request_model: str,
        tools: Sequence[Mapping[str, object]] | None,
        system: object | None,
        messages_format: TokenCountMessagesFormat,
        chat_params: Mapping[str, JsonValue],
    ) -> "TokenCountResponse | AnthropicCountFields | None":
        from litellm.llms.anthropic.count_tokens.transformation import (
            ChatCountTranslationError,
            anthropic_count_fields,
        )
        from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import count_tokens_publisher

        if count_tokens_publisher(model_to_use) != "anthropic":
            return None
        from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import VertexAIAnthropicConfig

        translated: Final = await anthropic_count_fields(
            model_to_use, messages or [], system, tools, messages_format, VertexAIAnthropicConfig(), chat_params
        )
        if isinstance(translated, ChatCountTranslationError):
            return translated.response(request_model, model_to_use, "vertex_ai_partner_models")
        return translated

    async def _claude_count_options(
        self,
        model_to_use: str,
        messages: Sequence[Mapping[str, object]],
        request_model: str,
        count_options: Mapping[str, JsonValue],
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, JsonValue] | TokenCountResponse:
        from litellm.litellm_core_utils.asyncify import asyncify
        from litellm.llms.anthropic.count_tokens.transformation import (
            ChatCountTranslationError,
            messages_count_options,
        )
        from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation import (
            VertexAIPartnerModelsAnthropicMessagesConfig,
        )
        from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import count_tokens_publisher

        if count_tokens_publisher(model_to_use) != "anthropic":
            return count_options
        options: Final = await asyncify(messages_count_options)(
            VertexAIPartnerModelsAnthropicMessagesConfig(),
            model_to_use,
            _JSON_MESSAGES.validate_python(messages),
            count_options,
            litellm_params,
        )
        if isinstance(options, ChatCountTranslationError):
            return options.response(request_model, model_to_use, "vertex_ai_partner_models")
        return options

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
        from litellm.llms.anthropic.common_utils import context_management_with_edits
        from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import count_tokens_publisher
        from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
            VertexAIError as PartnerVertexAIError,
        )
        from litellm.llms.vertex_ai.vertex_ai_partner_models.main import (
            VertexAIPartnerModels,
        )

        resolved_deployment: Final = deployment or {}
        raw_litellm_params: Final = copy.deepcopy(resolved_deployment.get("litellm_params", {}))

        if not VertexAIPartnerModels.is_vertex_partner_model(model_to_use) and not uses_vertex_gemini_api(
            model_to_use, decoded_json_object(raw_litellm_params) if raw_litellm_params else None
        ):
            return None

        without_count_route: Final = (
            VertexAIPartnerModels.is_vertex_partner_model(model_to_use) and count_tokens_publisher(model_to_use) is None
        )
        model_info: Final[object] = resolved_deployment.get("model_info") or {}
        if without_count_route and messages and decoded_json_object(model_info).get("custom_tokenizer") is not None:
            return None
        if without_count_route:
            return TokenCountResponse(
                total_tokens=0,
                request_model=request_model,
                model_used=model_to_use,
                tokenizer_type="vertex_ai_partner_models",
                error=True,
                error_message=f"LiteLLM does not support counting tokens for Vertex AI model {model_to_use}.",
                status_code=400,
            )

        # Check if this is a partner model (Claude, Mistral, etc.)
        if VertexAIPartnerModels.is_vertex_partner_model(model_to_use):
            translated: Final = await self._translated_claude_request(
                model_to_use=model_to_use,
                messages=messages,
                request_model=request_model,
                tools=tools,
                system=system,
                messages_format=messages_format,
                chat_params=chat_params,
            )
            if isinstance(translated, TokenCountResponse):
                return translated
            partner_litellm_params: Final = dict(decoded_json_object(raw_litellm_params))
            partner_count_options: Final = (
                translated.options
                if translated is not None
                else await self._claude_count_options(
                    model_to_use, messages or [], request_model, count_options, partner_litellm_params
                )
            )
            if isinstance(partner_count_options, TokenCountResponse):
                return partner_count_options

            # Use partner models token counter
            partner_models_handler: Final = VertexAIPartnerModels()

            # Extract vertex-specific params from litellm_params
            vertex_project = partner_litellm_params.get("vertex_project") or partner_litellm_params.get(
                "vertex_ai_project"
            )

            vertex_location = partner_litellm_params.get("vertex_location") or partner_litellm_params.get(
                "vertex_ai_location"
            )

            # Count tokens not available on global location: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/count-tokens
            vertex_location = partner_litellm_params.get("vertex_count_tokens_location") or vertex_location

            vertex_credentials: Final = partner_litellm_params.get("vertex_credentials") or partner_litellm_params.get(
                "vertex_ai_credentials"
            )

            try:
                result = await partner_models_handler.count_tokens(
                    model=model_to_use,
                    messages=(
                        (messages or []) if translated is None else [dict(message) for message in translated.messages]
                    ),
                    litellm_params=partner_litellm_params,
                    vertex_project=vertex_project,
                    vertex_location=vertex_location,
                    vertex_credentials=vertex_credentials,
                    system=system if translated is None else translated.system,
                    tools=(
                        tools
                        if translated is None
                        else None
                        if translated.tools is None
                        else [dict(tool) for tool in translated.tools]
                    ),
                    count_options=partner_count_options,
                    context_management=(
                        None if context_management is None else context_management_with_edits(context_management.spec)
                    ),
                )
            except (PartnerVertexAIError, httpx.HTTPStatusError) as e:
                status_code: Final = e.response.status_code
                error_message: Final = e.message if isinstance(e, PartnerVertexAIError) else e.response.text
                verbose_logger.warning(
                    "Vertex AI partner CountTokens API error: status=%s, message=%s", status_code, error_message
                )
                return TokenCountResponse(
                    total_tokens=0,
                    request_model=request_model,
                    model_used=model_to_use,
                    tokenizer_type="vertex_ai_partner_models",
                    error=True,
                    error_message=error_message,
                    status_code=status_code,
                )

            if result is not None:
                return TokenCountResponse.model_validate(
                    {
                        "total_tokens": result.get("input_tokens", 0),
                        "request_model": request_model,
                        "model_used": model_to_use,
                        "tokenizer_type": result.get("tokenizer_used", ""),
                        "original_response": result,
                    }
                )
        else:
            from litellm.llms.anthropic.messages.context_management.inference_view import (
                InferenceRequestViewError,
                count_context_edits,
                inference_request_view,
            )
            from litellm.llms.vertex_ai.count_tokens.context import (
                VertexGeminiCountContextError,
                count_context_error_response,
                gemini_count_contents,
                malformed_messages_error,
                provider_error_response,
                unconvertible_messages_error,
                vertex_gemini_count_context,
            )
            from litellm.llms.vertex_ai.count_tokens.handler import VertexAITokenCounter

            gemini_litellm_params: Final = decoded_json_object(raw_litellm_params)
            request_view: Final = await inference_request_view(
                messages or [],
                system,
                messages_format,
                count_context_edits(context_management, tools, gemini_litellm_params, model_to_use),
            )
            if isinstance(request_view, InferenceRequestViewError):
                return count_context_error_response(request_view, request_model, model_to_use)
            count_context: Final = await asyncio.to_thread(
                vertex_gemini_count_context,
                system=request_view.system,
                tools=tools,
                model=model_to_use,
                allow_parameters_json_schema=False,
                custom_llm_provider="vertex_ai",
            )
            if isinstance(count_context, VertexGeminiCountContextError):
                return count_context_error_response(count_context, request_model, model_to_use)
            blocks_error: Final = unconvertible_messages_error(
                request_view.messages, messages_format
            ) or malformed_messages_error(messages, messages_format, resolved_deployment)
            if blocks_error is not None:
                return count_context_error_response(blocks_error, request_model, model_to_use)

            resolved_contents: Final = (
                contents
                if contents is not None
                else await gemini_count_contents(
                    request_view.messages, messages_format, model_to_use, "vertex_ai", gemini_litellm_params
                )
            )
            if isinstance(resolved_contents, VertexGeminiCountContextError):
                return count_context_error_response(resolved_contents, request_model, model_to_use)

            try:
                result = await VertexAITokenCounter().acount_tokens(
                    **_ForwardedCountTokensParams(
                        **{k: v for k, v in gemini_litellm_params.items() if k not in _COUNT_TOKENS_REQUEST_FIELDS}
                    ),
                    model=model_to_use,
                    contents=resolved_contents,
                    system_instruction=count_context.system_instruction,
                    tools=count_context.tools,
                )
            except litellm.APIError as error:
                return provider_error_response(error, request_model, model_to_use)

            if "totalTokens" in result:
                return TokenCountResponse.model_validate(
                    {
                        "total_tokens": result["totalTokens"],
                        "request_model": request_model,
                        "model_used": model_to_use,
                        "tokenizer_type": result.get("tokenizer_used", "gemini"),
                        "original_response": result,
                    }
                )

        return None
