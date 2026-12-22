import asyncio
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias, cast
from urllib.parse import parse_qs, urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import VERTEX_BATCH_PREDICTION_JOBS_ROUTE
from litellm.cost.rerank.calculator import rerank_cost
from litellm.cost.shared.usage import InteractionsUsageObjectTransformation
from litellm.litellm_core_utils.core_helpers import (
    SupportsGet,
    as_object_list,
    as_str_mapping,
    iter_items,
    joined,
    loads_json_object,
    require_get,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_param
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.vertex_ai.common_utils import (
    get_vertex_ai_lyria_generation_cost,
    get_vertex_location_from_url,
    get_vertex_model_id_from_url,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    ModelResponseIterator as VertexModelResponseIterator,
)
from litellm.llms.vertex_ai.rerank.transformation import VertexAIRerankConfig
from litellm.llms.vertex_ai.vector_stores.search_api.transformation import (
    VertexSearchAPIVectorStoreConfig,
)
from litellm.llms.vertex_ai.videos.transformation import VertexAIVideoConfig
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import (
    end_user_id_from_metadata,
    is_collection_route,
    log_batch_registration_result,
    optional_str,
    request_tags_from_metadata,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.utils import (
    Choices,
    EmbeddingResponse,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    SpecialEnums,
    StandardPassThroughResponseObject,
    TextCompletionResponse,
    Usage,
)

vertex_search_api_config: Final = VertexSearchAPIVectorStoreConfig()
GEMINI_API_HOST_SUFFIX: Final = "generativelanguage.googleapis.com"
GOOGLE_AI_HOST_SUFFIXES: Final = (
    GEMINI_API_HOST_SUFFIX,
    "aiplatform.googleapis.com",
    "discoveryengine.googleapis.com",
)
_VERTEX_MULTI_REGION_HOST: Final = re.compile(r"aiplatform\.[a-z0-9-]+\.rep\.googleapis\.com")


def _is_host_or_subdomain(hostname: str, suffix: str) -> bool:
    return hostname == suffix or hostname.endswith((f".{suffix}", f"-{suffix}"))


if TYPE_CHECKING:
    from litellm.types.utils import LiteLLMBatch

    from ..success_handler import PassThroughEndpointLogging
else:
    PassThroughEndpointLogging = Any
    LiteLLMBatch = Any

DISCOVERY_RANK_URL: Final = re.compile(
    r"https://discoveryengine\.googleapis\.com/v1(?:beta|alpha)?/projects/[^/?#]+/locations/[^/?#]+/"
    r"rankingConfigs/[^/?#]+:rank(?:[?#]|$)"
)
# Vertex Decisions API: `/v1[beta1]/projects/{p}/locations/{l}/decisions` (also the `decisions:create` verb). The model
# is in the request body, usage in the response's `usage` block. Other providers' `/decisions` paths are not matched.
_DECISIONS_PATH: Final = re.compile(r"/projects/[^/]+/locations/[^/]+/decisions(?::create)?/?$")


class _DecisionsUsage(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, strict=True, hide_input_in_errors=True)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(default=0, ge=0)


class _DecisionsResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, hide_input_in_errors=True)
    usage: _DecisionsUsage


_VERTEX_INTERACTIONS_PATH: Final = re.compile(r"/projects/[^/]+/locations/[^/]+/interactions/?$")
_INTERACTION_ITEM_PATH: Final = re.compile(r"/interactions/([^/]+)/?$")
_PENDING_INTERACTION_STATUSES: Final = frozenset({"queued", "in_progress"})
_INTERACTIONS_RESPONSE_BODY: Final = TypeAdapter(dict[str, object])
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))

_InteractionsLogging: TypeAlias = tuple[ModelResponse | None, dict[str, object]]


def _interactions_model(
    response_body: Mapping[str, object],
    request_body: Mapping[str, object] | None,
) -> str | None:
    response_model: Final = response_body.get("model")
    if isinstance(response_model, str) and response_model:
        return response_model
    request_model: Final = (request_body or {}).get("model")
    if isinstance(request_model, str) and request_model:
        return request_model
    return None


def _stream_events(chunks: Iterable[str]) -> Iterator[Mapping[str, object]]:
    return filter(None, (loads_json_object(chunk.lstrip().removeprefix("data:")) for chunk in chunks))


def _stream_interactions(chunks: Iterable[str]) -> Iterator[Mapping[str, object]]:
    return filter(None, (as_str_mapping(event.get("interaction")) for event in _stream_events(chunks)))


def _last_interaction_with_usage(all_chunks: Sequence[str]) -> Mapping[str, object] | None:
    return next((item for item in _stream_interactions(reversed(all_chunks)) if item.get("usage")), None)


def _record_vertex_location(logging_obj: LiteLLMLoggingObj, url_route: str) -> str | None:
    vertex_location: Final = get_vertex_location_from_url(url_route)
    if vertex_location is not None:
        logging_obj.optional_params["vertex_location"] = vertex_location
    return vertex_location


def _dict_getter(value: object) -> SupportsGet | None:
    """The value's key reader when it is a dict, else None."""
    return require_get(value) if _is_dict(value) else None


def _is_dict(value: object) -> bool:
    return isinstance(value, dict)


def _is_lyria(model: str) -> bool:
    return get_vertex_ai_lyria_generation_cost(model=model) is not None


def _candidate_parts(candidate: object) -> Sequence[object]:
    candidate_fields: Final = _dict_getter(candidate)
    content: Final = None if candidate_fields is None else _dict_getter(candidate_fields.get("content"))
    return (None if content is None else as_object_list(content.get("parts"))) or ()


def _is_audio_part(part: object) -> bool:
    part_fields: Final = _dict_getter(part)
    inline_data: Final = None if part_fields is None else _dict_getter(part_fields.get("inlineData"))
    mime_type: Final = None if inline_data is None else inline_data.get("mimeType")
    return isinstance(mime_type, str) and mime_type.startswith("audio/")


def _generate_content_audio_clip_count(response_body: Mapping[str, object]) -> int:
    candidates: Final = as_object_list(response_body.get("candidates")) or ()
    return sum(1 for part in chain.from_iterable(map(_candidate_parts, candidates)) if _is_audio_part(part))


def _has_audio_payload(output: object) -> bool:
    fields: Final = as_str_mapping(output)
    return fields is not None and fields.get("type") == "audio" and bool(fields.get("data") or fields.get("uri"))


def _model_output_step_clips(value: object) -> int | None:
    step: Final = as_str_mapping(value)
    if step is None or step.get("type") != "model_output":
        return None
    return sum(map(_has_audio_payload, as_object_list(step.get("content")) or ()))


def _interactions_audio_clip_count(response_body: Mapping[str, object]) -> int:
    steps: Final = as_object_list(response_body.get("steps"))
    if steps is not None:
        return sum(_model_output_step_clips(step) or 0 for step in steps)
    return sum(map(_has_audio_payload, as_object_list(response_body.get("outputs")) or ()))


def _interaction_content_event(event: Mapping[str, object]) -> tuple[object, int | None, int | None]:
    kind: Final = event.get("event_type")
    raw_index: Final = event.get("index")
    index: Final = raw_index if isinstance(raw_index, int) else None
    if kind == "step.start":
        return kind, index, _model_output_step_clips(event.get("step"))
    output: Final = event.get("content" if kind == "content.start" else "delta")
    return kind, index, int(_has_audio_payload(output))


def _completed_interaction_audio_clips(chunks: Iterable[str]) -> Iterator[int]:
    pending: Final[dict[int | None, int]] = {}  # mutable-ok: interleaved outputs accrue clips until their stop
    for kind, index, clips in map(_interaction_content_event, _stream_events(chunks)):
        if kind in ("content.start", "step.start"):
            if clips is None:
                pending.pop(index, None)
            else:
                pending[index] = clips
        elif kind in ("content.delta", "step.delta") and clips:
            if kind == "content.delta" or index in pending:
                pending[index] = max(pending.get(index, 0), clips)
        elif kind in ("content.stop", "step.stop"):
            yield pending.pop(index, 0)


class GeminiSseChunkParser(VertexModelResponseIterator):
    def parse_sse_chunk(self, chunk: str) -> ModelResponseStream | None:
        return self._common_chunk_parsing_logic(chunk=chunk)


class _DictChunkParser(Protocol):
    def chunk_parser(self, chunk: dict[str, object]) -> ModelResponseStream: ...


def _dict_chunk_parser(iterator: _DictChunkParser) -> _DictChunkParser:
    return iterator


class VertexPassthroughLoggingHandler:
    @staticmethod
    def is_interactions_route(url_route: str) -> bool:
        return urlparse(url_route).path.rstrip("/").endswith("/interactions")

    @staticmethod
    def is_vertex_interactions_route(url_route: str) -> bool:
        return _VERTEX_INTERACTIONS_PATH.search(urlparse(url_route).path) is not None

    @staticmethod
    def interactions_provider(url_route: str, custom_llm_provider: str | None) -> Literal["vertex_ai", "gemini"] | None:
        if not VertexPassthroughLoggingHandler.is_interactions_route(url_route):
            return None
        if custom_llm_provider == "gemini":
            return "gemini"
        return "vertex_ai" if VertexPassthroughLoggingHandler.is_vertex_interactions_route(url_route) else None

    @staticmethod
    def interaction_id_of_item_route(url_route: str) -> str | None:
        match: Final = _INTERACTION_ITEM_PATH.search(urlparse(url_route).path)
        return None if match is None else match.group(1)

    @staticmethod
    def creates_pollable_background_interaction(
        method: str,
        url_route: str,
        request_body: Mapping[str, object],
        response_body: Mapping[str, object],
    ) -> bool:
        return (
            method == "POST"
            and VertexPassthroughLoggingHandler.is_interactions_route(url_route)
            and request_body.get("background") is True
            and response_body.get("status") in _PENDING_INTERACTION_STATUSES
            and isinstance(response_body.get("id"), str)
        )

    @staticmethod
    def background_interaction_left_unfinished_by_stream(all_chunks: Sequence[str]) -> Mapping[str, object] | None:
        if _last_interaction_with_usage(all_chunks) is not None:
            return None
        return next(
            (
                interaction
                for interaction in _stream_interactions(all_chunks)
                if interaction.get("status") in _PENDING_INTERACTION_STATUSES
            ),
            None,
        )

    @staticmethod
    def is_finished_interaction(response_body: Mapping[str, object]) -> bool:
        return response_body.get(
            "status"
        ) not in _PENDING_INTERACTION_STATUSES and InteractionsUsageObjectTransformation.is_interactions_usage_object(
            response_body.get("usage")
        )

    @staticmethod
    def interactions_passthrough_handler(
        httpx_response: httpx.Response,
        request_body: Mapping[str, object] | None,
        logging_obj: LiteLLMLoggingObj,
        kwargs: dict[str, object],
        start_time: datetime,
        end_time: datetime,
        custom_llm_provider: Literal["vertex_ai", "gemini"],
        vertex_location: str | None,
    ) -> PassThroughEndpointLoggingTypedDict:
        response_body: Final = _INTERACTIONS_RESPONSE_BODY.validate_python(httpx_response.json())
        result, logging_kwargs = VertexPassthroughLoggingHandler._interactions_logging_result(
            response_body=response_body,
            request_body=request_body,
            logging_obj=logging_obj,
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            custom_llm_provider=custom_llm_provider,
            vertex_location=vertex_location,
        )
        model: Final = _interactions_model(response_body, request_body)
        if custom_llm_provider != "vertex_ai" or model is None or not _is_lyria(model):
            return {"result": result, "kwargs": logging_kwargs}
        return {
            "result": result,
            "kwargs": VertexPassthroughLoggingHandler._lyria_clip_cost_kwargs(
                logging_obj=logging_obj,
                model=model,
                kwargs=logging_kwargs,
                clip_count=_interactions_audio_clip_count(response_body),
            ),
        }

    @staticmethod
    def interactions_stream_passthrough_handler(
        all_chunks: Sequence[str],
        request_body: Mapping[str, object] | None,
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime,
        end_time: datetime,
        custom_llm_provider: Literal["vertex_ai", "gemini"],
        url_route: str,
    ) -> _InteractionsLogging:
        vertex_location: Final = _record_vertex_location(logging_obj, url_route)
        interaction: Final = _last_interaction_with_usage(all_chunks) or {}
        result, kwargs = VertexPassthroughLoggingHandler._interactions_logging_result(
            response_body=interaction,
            request_body=request_body,
            logging_obj=logging_obj,
            kwargs={},
            start_time=start_time,
            end_time=end_time,
            custom_llm_provider=custom_llm_provider,
            vertex_location=vertex_location,
        )

        model: Final = _interactions_model(interaction, request_body)
        if custom_llm_provider != "vertex_ai" or model is None or not _is_lyria(model):
            return result, kwargs
        clips: Final = sum(_completed_interaction_audio_clips(all_chunks))
        return result, VertexPassthroughLoggingHandler._lyria_clip_cost_kwargs(
            logging_obj, model, kwargs, clips, streaming_response=result
        )

    @staticmethod
    def _interactions_logging_result(
        response_body: Mapping[str, object],
        request_body: Mapping[str, object] | None,
        logging_obj: LiteLLMLoggingObj,
        kwargs: Mapping[str, object],
        start_time: datetime,
        end_time: datetime,
        custom_llm_provider: Literal["vertex_ai", "gemini"],
        vertex_location: str | None,
    ) -> _InteractionsLogging:
        usage_object: Final = response_body.get("usage")
        model: Final = _interactions_model(response_body, request_body)
        if model is None or not InteractionsUsageObjectTransformation.is_interactions_usage_object(usage_object):
            return None, {**kwargs}

        litellm_model_response: Final = ModelResponse(
            model=model,
            usage=InteractionsUsageObjectTransformation.transform_interactions_usage_object(
                _JSON_OBJECT.validate_python(usage_object)
            ),
        )
        logging_obj.custom_llm_provider = custom_llm_provider
        logging_kwargs: Final = (
            VertexPassthroughLoggingHandler._create_vertex_response_logging_payload_for_generate_content(
                litellm_model_response=litellm_model_response,
                model=model,
                kwargs={**kwargs},
                start_time=start_time,
                end_time=end_time,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                vertex_location=vertex_location,
            )
        )
        return litellm_model_response, {**logging_kwargs, "custom_llm_provider": custom_llm_provider}

    @staticmethod
    def vertex_passthrough_handler(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict[str, object] | None = None,
        **kwargs: object,
    ) -> PassThroughEndpointLoggingTypedDict:
        vertex_location: Final = _record_vertex_location(logging_obj, url_route)
        billed_from_body: Final = VertexPassthroughLoggingHandler._request_body_billed_route(
            httpx_response=httpx_response,
            logging_obj=logging_obj,
            url_route=url_route,
            kwargs=kwargs,
            request_body=request_body,
            vertex_location=vertex_location,
        )
        if billed_from_body is not None:
            return billed_from_body
        if VertexPassthroughLoggingHandler.is_interactions_route(url_route):
            return VertexPassthroughLoggingHandler.interactions_passthrough_handler(
                httpx_response=httpx_response,
                request_body=request_body,
                logging_obj=logging_obj,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
                custom_llm_provider="vertex_ai",
                vertex_location=vertex_location,
            )
        if "predictLongRunning" in url_route:
            model = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)

            vertex_video_config: Final = VertexAIVideoConfig()
            litellm_video_response: Final = vertex_video_config.transform_video_create_response(
                model=model,
                raw_response=httpx_response,
                logging_obj=logging_obj,
                custom_llm_provider="vertex_ai",
                request_data=request_body,
            )

            logging_obj.model = model
            logging_obj.model_call_details["model"] = model
            logging_obj.model_call_details["custom_llm_provider"] = "vertex_ai"
            logging_obj.custom_llm_provider = "vertex_ai"

            response_cost = litellm.completion_cost(
                completion_response=litellm_video_response,
                model=model,
                custom_llm_provider="vertex_ai",
                call_type="create_video",
                vertex_location=vertex_location,
            )

            # Set response_cost in _hidden_params to prevent recalculation
            if not hasattr(litellm_video_response, "_hidden_params"):
                litellm_video_response.hidden_params = {}
            litellm_video_response.hidden_params["response_cost"] = response_cost

            kwargs["response_cost"] = response_cost
            kwargs["model"] = model
            kwargs["custom_llm_provider"] = "vertex_ai"
            logging_obj.model_call_details["response_cost"] = response_cost

            return {
                "result": litellm_video_response,
                "kwargs": kwargs,
            }

        elif "generateContent" in url_route:
            model = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)

            instance_of_vertex_llm: Final = litellm.VertexGeminiConfig()
            litellm_model_response: Final[ModelResponse] = instance_of_vertex_llm.transform_pass_through_response(
                model=model, raw_response=httpx_response, logging_obj=logging_obj
            )
            generate_content_provider: Final = VertexPassthroughLoggingHandler._get_custom_llm_provider(
                url_route, logging_obj
            )
            kwargs = VertexPassthroughLoggingHandler._create_vertex_response_logging_payload_for_generate_content(
                litellm_model_response=litellm_model_response,
                model=model,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
                logging_obj=logging_obj,
                custom_llm_provider=generate_content_provider,
                vertex_location=vertex_location,
            )
            if generate_content_provider != "vertex_ai" or not _is_lyria(model):
                return {"result": litellm_model_response, "kwargs": kwargs}
            return {
                "result": litellm_model_response,
                "kwargs": VertexPassthroughLoggingHandler._lyria_clip_cost_kwargs(
                    logging_obj=logging_obj,
                    model=model,
                    kwargs=kwargs,
                    clip_count=_generate_content_audio_clip_count(_JSON_OBJECT.validate_python(httpx_response.json())),
                ),
            }

        elif "embedContent" in url_route or "batchEmbedContents" in url_route:
            return VertexPassthroughLoggingHandler._handle_embed_content_response(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                kwargs=kwargs,
                request_body=request_body,
            )
        elif "predict" in url_route:
            return VertexPassthroughLoggingHandler._handle_predict_response(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                kwargs=kwargs,
            )
        elif "rawPredict" in url_route or "streamRawPredict" in url_route:
            from litellm.llms.vertex_ai.vertex_ai_partner_models import (
                get_vertex_ai_partner_model_config,
            )

            model = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)
            vertex_publisher_or_api_spec = VertexPassthroughLoggingHandler._get_vertex_publisher_or_api_spec_from_url(
                url_route
            )

            _json_response: Final = _DECODED_JSON.validate_python(httpx_response.json())

            litellm_prediction_response = ModelResponse()

            if vertex_publisher_or_api_spec is not None:
                vertex_ai_partner_model_config: Final = get_vertex_ai_partner_model_config(
                    model=model,
                    vertex_publisher_or_api_spec=vertex_publisher_or_api_spec,
                )
                litellm_prediction_response = vertex_ai_partner_model_config.transform_response(
                    model=model,
                    raw_response=httpx_response,
                    model_response=litellm_prediction_response,
                    logging_obj=logging_obj,
                    request_data={},
                    encoding=litellm.encoding,
                    optional_params={},
                    litellm_params={},
                    api_key="",
                    messages=[
                        {
                            "role": "user",
                            "content": "no-message-pass-through-endpoint",
                        }
                    ],
                )

            kwargs = VertexPassthroughLoggingHandler._create_vertex_response_logging_payload_for_generate_content(
                litellm_model_response=litellm_prediction_response,
                model="vertex_ai/" + model,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
                logging_obj=logging_obj,
                custom_llm_provider="vertex_ai",
                vertex_location=vertex_location,
            )

            return {
                "result": litellm_prediction_response,
                "kwargs": kwargs,
            }
        elif "search" in url_route:
            litellm_vs_response: Final = vertex_search_api_config.transform_search_vector_store_response(
                response=httpx_response,
                litellm_logging_obj=logging_obj,
            )
            response_cost = litellm.completion_cost(
                completion_response=litellm_vs_response,
                model="vertex_ai/search_api",
                custom_llm_provider="vertex_ai",
                call_type="vector_store_search",
                vertex_location=vertex_location,
            )

            standard_pass_through_response_object: Final[StandardPassThroughResponseObject] = {
                "response": cast(dict, litellm_vs_response),
            }

            kwargs["response_cost"] = response_cost
            kwargs["model"] = "vertex_ai/search_api"
            logging_obj.model_call_details.setdefault("litellm_params", {})
            logging_obj.model_call_details["litellm_params"]["base_model"] = "vertex_ai/search_api"
            logging_obj.model_call_details["response_cost"] = response_cost

            return {
                "result": standard_pass_through_response_object,
                "kwargs": kwargs,
            }
        elif "batchPredictionJobs" in url_route:
            return VertexPassthroughLoggingHandler.batch_prediction_jobs_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                **kwargs,
            )
        else:
            return {
                "result": None,
                "kwargs": kwargs,
            }

    @staticmethod
    def _handle_predict_response(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        kwargs: dict[str, object],
    ) -> PassThroughEndpointLoggingTypedDict:
        """Handle predict endpoint responses (embeddings, image generation)."""
        from litellm.llms.vertex_ai.image_generation.image_generation_handler import (
            VertexImageGeneration,
        )
        from litellm.llms.vertex_ai.multimodal_embeddings.transformation import (
            VertexAIMultimodalEmbeddingConfig,
        )
        from litellm.types.utils import PassthroughCallTypes

        vertex_image_generation_class: Final = VertexImageGeneration()

        model: Final = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)

        _json_response: Final = _JSON_OBJECT.validate_python(httpx_response.json())

        litellm_prediction_response: ModelResponse | EmbeddingResponse | ImageResponse = ModelResponse()
        if VertexPassthroughLoggingHandler._is_audio_predict_response(
            model=model,
            json_response=_json_response,
        ):
            return VertexPassthroughLoggingHandler._handle_audio_predict_response(
                json_response=_json_response,
                logging_obj=logging_obj,
                model=model,
                kwargs=kwargs,
            )
        if vertex_image_generation_class.is_image_generation_response(_json_response):
            litellm_prediction_response = vertex_image_generation_class.process_image_generation_response(
                _json_response,
                model_response=litellm.ImageResponse(),
                model=model,
            )

            logging_obj.call_type = PassthroughCallTypes.passthrough_image_generation.value
        elif VertexPassthroughLoggingHandler._is_multimodal_embedding_response(
            json_response=_json_response,
        ):
            # Use multimodal embedding transformation
            vertex_multimodal_config: Final = VertexAIMultimodalEmbeddingConfig()
            litellm_prediction_response = vertex_multimodal_config.transform_embedding_response(
                model=model,
                raw_response=httpx_response,
                model_response=litellm.EmbeddingResponse(),
                logging_obj=logging_obj,
                api_key="",
                request_data={},
                optional_params={},
                litellm_params={},
            )
        else:
            litellm_prediction_response = litellm.vertexAITextEmbeddingConfig.transform_vertex_response_to_openai(
                response=_json_response,
                model=model,
                model_response=litellm.EmbeddingResponse(),
            )
        if isinstance(litellm_prediction_response, litellm.EmbeddingResponse):
            litellm_prediction_response.model = model

        logging_obj.model = model
        logging_obj.model_call_details["model"] = logging_obj.model
        logging_obj.model_call_details["custom_llm_provider"] = "vertex_ai"
        logging_obj.custom_llm_provider = "vertex_ai"
        response_cost: Final = litellm.completion_cost(
            completion_response=litellm_prediction_response,
            model=model,
            custom_llm_provider="vertex_ai",
            vertex_location=get_vertex_location_from_url(url_route),
        )

        kwargs["response_cost"] = response_cost
        kwargs["model"] = model
        kwargs["custom_llm_provider"] = "vertex_ai"
        logging_obj.model_call_details["response_cost"] = response_cost

        return {
            "result": litellm_prediction_response,
            "kwargs": kwargs,
        }

    @staticmethod
    def _handle_audio_predict_response(
        json_response: dict,  # mutable-ok: passthrough logging receives the decoded provider response dictionary
        logging_obj: LiteLLMLoggingObj,
        model: str,
        kwargs: Mapping[str, object],
    ) -> PassThroughEndpointLoggingTypedDict:
        standard_pass_through_response_object: Final[StandardPassThroughResponseObject] = {
            "response": json_response,
        }
        return {
            "result": standard_pass_through_response_object,
            "kwargs": VertexPassthroughLoggingHandler._lyria_clip_cost_kwargs(
                logging_obj=logging_obj,
                model=model,
                kwargs=kwargs,
                clip_count=VertexPassthroughLoggingHandler._get_audio_prediction_count(json_response=json_response),
            ),
        }

    @staticmethod
    def _lyria_clip_cost_kwargs(
        logging_obj: LiteLLMLoggingObj,
        model: str,
        kwargs: Mapping[str, object],
        clip_count: int,
        streaming_response: ModelResponse | TextCompletionResponse | None = None,
    ) -> dict[str, object]:  # mutable-ok: PassThroughEndpointLoggingTypedDict types its kwargs as a dict
        response_cost: Final = (get_vertex_ai_lyria_generation_cost(model=model) or 0.0) * clip_count

        if streaming_response is not None:
            set_hidden_param(streaming_response, "response_cost", response_cost)
        logging_obj.model = model  # rebind-ok: passthrough attribution records the resolved Vertex model
        logging_obj.model_call_details[  # rebind-ok: passthrough attribution enriches callback metadata
            "model"
        ] = model
        logging_obj.model_call_details[  # rebind-ok: passthrough attribution enriches callback metadata
            "custom_llm_provider"
        ] = "vertex_ai"
        logging_obj.custom_llm_provider = (  # rebind-ok: attribution records the resolved provider
            "vertex_ai"
        )
        logging_obj.model_call_details[  # rebind-ok: passthrough attribution enriches callback metadata
            "response_cost"
        ] = response_cost
        return {**kwargs, "response_cost": response_cost, "model": model, "custom_llm_provider": "vertex_ai"}

    @staticmethod
    def _is_audio_predict_response(
        model: str,
        json_response: Mapping[str, object],
    ) -> bool:
        return (
            VertexPassthroughLoggingHandler._get_audio_prediction_count(json_response=json_response) > 0
            and get_vertex_ai_lyria_generation_cost(model=model) is not None
        )

    @staticmethod
    def _get_audio_prediction_count(
        json_response: Mapping[str, object],
    ) -> int:
        predictions: Final = as_object_list(json_response.get("predictions"))
        if predictions is None:
            return 0
        return sum(
            1
            for fields in (_dict_getter(prediction) for prediction in predictions)
            if fields is not None and (fields.get("audioContent") or fields.get("bytesBase64Encoded"))
        )

    @staticmethod
    def _extract_embed_content_input(request_body: Mapping[str, object] | None, batch: bool) -> str:
        """Extract raw input text from an :embedContent or :batchEmbedContents request body for token counting."""
        if not request_body:
            return ""
        if batch:
            part_lists: Final = (
                iter_items(require_get(require_get(req).get("content", {})).get("parts", []))
                for req in iter_items(request_body.get("requests", []))
            )
            texts: Final = [require_get(part).get("text", "") for part in chain.from_iterable(part_lists)]
            return joined(" ", texts)
        else:
            parts: Final = require_get(request_body.get("content", {})).get("parts", [])
            return joined(" ", (require_get(part).get("text", "") for part in iter_items(parts)))

    @staticmethod
    def is_decisions_route(url_route: str) -> bool:
        return _DECISIONS_PATH.search(urlparse(url_route).path) is not None

    @staticmethod
    def _decisions_usage(httpx_response: httpx.Response) -> Usage | None:
        """`usage.total_input_tokens` / `usage.total_output_tokens` of a Decisions response, None if absent or malformed."""
        try:
            usage: Final = _DecisionsResponse.model_validate_json(httpx_response.content).usage
        except ValidationError:
            return None
        return Usage(
            prompt_tokens=usage.total_input_tokens,
            completion_tokens=usage.total_output_tokens,
            total_tokens=usage.total_input_tokens + usage.total_output_tokens,
        )

    @staticmethod
    def _request_body_billed_route(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        kwargs: Mapping[str, object],
        request_body: Mapping[str, object] | None,
        vertex_location: str | None,
    ) -> PassThroughEndpointLoggingTypedDict | None:
        """Routes whose model comes from the request body (Discovery Engine rank, Decisions API).

        None when the route is neither, so the caller tries the URL-model routes next."""
        if DISCOVERY_RANK_URL.match(url_route):
            rank_model: Final = (
                None if request_body is None else request_body.get("model") or VertexAIRerankConfig.DEFAULT_MODEL
            )
            if request_body is None or not isinstance(rank_model, str):
                return {"result": None, "kwargs": dict(kwargs)}
            cost: Final = sum(rerank_cost(rank_model, "vertex_ai", VertexAIRerankConfig.billed_units(request_body)))
            billing: Final = {"response_cost": cost, "custom_llm_provider": "vertex_ai", "model": rank_model}
            logging_obj.model_call_details.update(billing)
            return {"result": None, "kwargs": {**kwargs, **billing}}
        if not VertexPassthroughLoggingHandler.is_decisions_route(url_route):
            return None
        return VertexPassthroughLoggingHandler._handle_decisions_response(
            httpx_response=httpx_response,
            logging_obj=logging_obj,
            url_route=url_route,
            kwargs=kwargs,
            request_body=request_body,
            vertex_location=vertex_location,
        )

    @staticmethod
    def _handle_decisions_response(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        kwargs: Mapping[str, object],
        request_body: Mapping[str, object] | None,
        vertex_location: str | None,
    ) -> PassThroughEndpointLoggingTypedDict:
        """Handle Decisions API responses (Gemini Decision models), priced like the `/v1/decisions` route."""
        requested_model: Final = None if request_body is None else request_body.get("model")
        usage: Final = VertexPassthroughLoggingHandler._decisions_usage(httpx_response)
        if not isinstance(requested_model, str) or not requested_model or usage is None:
            return {"result": None, "kwargs": dict(kwargs)}
        model: Final = requested_model.removeprefix("models/")
        custom_llm_provider: Final = VertexPassthroughLoggingHandler._get_custom_llm_provider(url_route, logging_obj)
        litellm_model_response: Final = ModelResponse(model=model, usage=usage)
        response_cost: Final = litellm.completion_cost(
            completion_response=litellm_model_response,
            model=model,
            custom_llm_provider=custom_llm_provider,
            call_type="decisions",
            vertex_location=vertex_location if custom_llm_provider == "vertex_ai" else None,
        )
        billing: Final = {"response_cost": response_cost, "custom_llm_provider": custom_llm_provider, "model": model}
        logging_obj.model_call_details.update(billing)
        return {"result": litellm_model_response, "kwargs": {**kwargs, **billing}}

    @staticmethod
    def _handle_embed_content_response(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        kwargs: dict[str, object],
        request_body: Mapping[str, object] | None = None,
    ) -> PassThroughEndpointLoggingTypedDict:
        """Handle Vertex :embedContent and :batchEmbedContents endpoint responses."""
        from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
            process_embed_content_response,
        )
        from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_transformation import (
            process_response as process_batch_embed_response,
        )

        model: Final = VertexPassthroughLoggingHandler.extract_model_from_url(url_route)
        response_json: Final = _DECODED_JSON.validate_python(httpx_response.json())
        is_batch: Final = "batchEmbedContents" in url_route

        input_text: Final = VertexPassthroughLoggingHandler._extract_embed_content_input(
            request_body=request_body, batch=is_batch
        )

        model_response: Final = litellm.EmbeddingResponse()
        if is_batch:
            litellm_embedding_response = process_batch_embed_response(
                input=input_text,
                model_response=model_response,
                model=model,
                _predictions=response_json,
            )
        else:
            litellm_embedding_response = process_embed_content_response(
                input=input_text,
                model_response=model_response,
                model=model,
                response_json=response_json,
            )

        custom_llm_provider: Final = VertexPassthroughLoggingHandler._get_custom_llm_provider(url_route, logging_obj)

        litellm_embedding_response.model = model
        logging_obj.model = model
        logging_obj.model_call_details["model"] = model
        logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
        logging_obj.custom_llm_provider = custom_llm_provider

        response_cost: Final = litellm.completion_cost(
            completion_response=litellm_embedding_response,
            model=model,
            custom_llm_provider=custom_llm_provider,
            vertex_location=get_vertex_location_from_url(url_route),
        )

        kwargs["response_cost"] = response_cost
        kwargs["model"] = model
        kwargs["custom_llm_provider"] = custom_llm_provider
        logging_obj.model_call_details["response_cost"] = response_cost

        return {
            "result": litellm_embedding_response,
            "kwargs": kwargs,
        }

    @staticmethod
    def handle_logging_vertex_collected_chunks(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: Mapping[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        all_chunks: list[str],
        model: str | None,
        end_time: datetime,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Takes raw chunks from Vertex passthrough endpoint and logs them in litellm callbacks

        - Builds complete response from chunks
        - Creates standard logging object
        - Logs in litellm callbacks
        """
        kwargs: dict[str, object] = {}
        vertex_location: Final = _record_vertex_location(litellm_logging_obj, url_route)
        model = model or VertexPassthroughLoggingHandler.extract_model_from_url(url_route)
        complete_streaming_response: Final = VertexPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=all_chunks,
            litellm_logging_obj=litellm_logging_obj,
            model=model,
            url_route=url_route,
        )

        if complete_streaming_response is None:
            verbose_proxy_logger.error(
                "Unable to build complete streaming response for Vertex passthrough endpoint, not logging..."
            )
            return {
                "result": None,
                "kwargs": kwargs,
            }

        provider: Final = VertexPassthroughLoggingHandler._get_custom_llm_provider(url_route, litellm_logging_obj)
        logging_kwargs: Final = (
            VertexPassthroughLoggingHandler._create_vertex_response_logging_payload_for_generate_content(
                litellm_model_response=complete_streaming_response,
                model=model,
                kwargs=kwargs,
                start_time=start_time,
                end_time=end_time,
                logging_obj=litellm_logging_obj,
                custom_llm_provider=provider,
                vertex_location=vertex_location,
            )
        )

        if provider == "vertex_ai" and "streamGenerateContent" in url_route and _is_lyria(model):
            clips: Final = sum(map(_generate_content_audio_clip_count, _stream_events(all_chunks)))
            return {
                "result": complete_streaming_response,
                "kwargs": VertexPassthroughLoggingHandler._lyria_clip_cost_kwargs(
                    litellm_logging_obj, model, logging_kwargs, clips, streaming_response=complete_streaming_response
                ),
            }
        return {
            "result": complete_streaming_response,
            "kwargs": logging_kwargs,
        }

    _handle_logging_vertex_collected_chunks = handle_logging_vertex_collected_chunks

    @staticmethod
    def _build_complete_streaming_response(
        all_chunks: Sequence[str],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        url_route: str,
    ) -> ModelResponse | TextCompletionResponse | None:
        if "generateContent" in url_route or "streamGenerateContent" in url_route:
            return VertexPassthroughLoggingHandler.build_gemini_stream_response(all_chunks, litellm_logging_obj)
        if "rawPredict" in url_route or "streamRawPredict" in url_route:
            from litellm.llms.anthropic.chat.handler import ModelResponseIterator
            from litellm.llms.base_llm.base_model_iterator import (
                BaseModelResponseIterator,
            )

            anthropic_iterator: Final = _dict_chunk_parser(
                ModelResponseIterator(
                    streaming_response=None,
                    sync_stream=False,
                )
            )
            dict_chunks: Final = (BaseModelResponseIterator.string_to_dict_parser(chunk) for chunk in all_chunks)
            return VertexPassthroughLoggingHandler._assembled_stream_response(
                [anthropic_iterator.chunk_parser(dict_chunk) for dict_chunk in dict_chunks if dict_chunk is not None]
            )
        return None

    @staticmethod
    def build_gemini_stream_response(
        all_chunks: Sequence[str],
        litellm_logging_obj: LiteLLMLoggingObj,
        count_prompt_tokens: Callable[[], int] | None = None,
    ) -> ModelResponse | TextCompletionResponse | None:
        vertex_iterator: Final = GeminiSseChunkParser(
            streaming_response=None,
            sync_stream=False,
            logging_obj=litellm_logging_obj,
            returns_provider_audio=True,
        )
        return VertexPassthroughLoggingHandler._assembled_stream_response(
            [vertex_iterator.parse_sse_chunk(chunk) for chunk in all_chunks], count_prompt_tokens
        )

    @staticmethod
    def _assembled_stream_response(
        parsed_chunks: Sequence[ModelResponseStream | None],
        count_prompt_tokens: Callable[[], int] | None = None,
    ) -> ModelResponse | TextCompletionResponse | None:
        if len(parsed_chunks) == 0:
            return None
        all_openai_chunks: Final = [parsed_chunk for parsed_chunk in parsed_chunks if parsed_chunk is not None]

        complete_streaming_response: Final = litellm.stream_chunk_builder(
            chunks=all_openai_chunks, count_prompt_tokens=count_prompt_tokens
        )
        VertexPassthroughLoggingHandler._drop_location_blind_stream_builder_cost(complete_streaming_response)

        return complete_streaming_response

    @staticmethod
    def _drop_location_blind_stream_builder_cost(response: ModelResponse | TextCompletionResponse | None) -> None:
        hidden_params: Final = get_hidden_params(response)
        if hidden_params is not None:
            hidden_params.pop("response_cost", None)

    @staticmethod
    def extract_model_from_url(url: str) -> str:
        return get_vertex_model_id_from_url(url) or "unknown"

    @staticmethod
    def model_from_url_route(url_route: str) -> str | None:
        parsed_url: Final = urlparse(url_route)
        model: Final = get_vertex_model_id_from_url(parsed_url.path)
        if model is None:
            return "vertex_ai/search_api" if ":search" in parsed_url.path else None
        streamed: Final = "sse" in parse_qs(parsed_url.query).get("alt", ())
        if parsed_url.path.endswith((":rawPredict", ":streamRawPredict")) and not streamed:
            return f"vertex_ai/{model}"
        return model

    @staticmethod
    def extract_model_name_from_vertex_path(vertex_model_path: str) -> str:
        """
        Extract the actual model name from a Vertex AI model path.

        Examples:
        - publishers/google/models/gemini-2.5-flash -> gemini-2.5-flash
        - projects/PROJECT_ID/locations/LOCATION/models/MODEL_ID -> MODEL_ID

        Args:
            vertex_model_path: The full Vertex AI model path

        Returns:
            The extracted model name for use with LiteLLM
        """
        # Handle publishers/google/models/ format
        if (
            "publishers/" in vertex_model_path
            and "models/" in vertex_model_path
            or "projects/" in vertex_model_path
            and "models/" in vertex_model_path
        ):
            # Extract everything after the last models/
            parts: Final = vertex_model_path.split("models/")
            if len(parts) > 1:
                return parts[-1]

        # If no recognized pattern, return the original path
        return vertex_model_path

    @staticmethod
    def _get_vertex_publisher_or_api_spec_from_url(url: str) -> str | None:
        # Check for specific Vertex AI partner publishers
        if "/publishers/mistralai/" in url:
            return "mistralai"
        elif "/publishers/anthropic/" in url:
            return "anthropic"
        elif "/publishers/ai21/" in url:
            return "ai21"
        elif "/endpoints/openapi/" in url:
            return "openapi"
        return None

    @staticmethod
    def is_google_ai_url(url: str) -> bool:
        hostname: Final = urlparse(url).hostname
        return hostname is not None and (
            any(_is_host_or_subdomain(hostname, suffix) for suffix in GOOGLE_AI_HOST_SUFFIXES)
            or _VERTEX_MULTI_REGION_HOST.fullmatch(hostname) is not None
        )

    @staticmethod
    def is_gemini_api_host(url: str) -> bool:
        hostname: Final = urlparse(url).hostname
        return hostname is not None and (
            hostname == GEMINI_API_HOST_SUFFIX or hostname.endswith(f".{GEMINI_API_HOST_SUFFIX}")
        )

    @staticmethod
    def custom_llm_provider_from_url(url: str) -> str:
        if VertexPassthroughLoggingHandler.is_gemini_api_host(url):
            return litellm.LlmProviders.GEMINI.value
        return litellm.LlmProviders.VERTEX_AI.value

    @staticmethod
    def _get_custom_llm_provider(url: str, logging_obj: LiteLLMLoggingObj) -> str:
        if logging_obj.model_call_details.get("custom_llm_provider") == litellm.LlmProviders.GEMINI.value:
            return litellm.LlmProviders.GEMINI.value
        return VertexPassthroughLoggingHandler.custom_llm_provider_from_url(url)

    @staticmethod
    def _is_multimodal_embedding_response(json_response: Mapping[str, object]) -> bool:
        """
        Detect if the response is from a multimodal embedding request.

        Check if the response contains multimodal embedding fields:
            - Docs: https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api#response-body


        Args:
            json_response: The JSON response from Vertex AI

        Returns:
            bool: True if this is a multimodal embedding response
        """
        # Check if response contains multimodal embedding fields
        if "predictions" in json_response:
            predictions: Final = json_response["predictions"]
            for prediction in iter_items(predictions):
                if isinstance(prediction, dict):
                    # Check for multimodal embedding response fields
                    if any(
                        key in prediction
                        for key in [
                            "textEmbedding",
                            "imageEmbedding",
                            "videoEmbeddings",
                        ]
                    ):
                        return True

        return False

    @staticmethod
    def _create_vertex_response_logging_payload_for_generate_content(
        litellm_model_response: ModelResponse | TextCompletionResponse,
        model: str,
        kwargs: dict[str, object],
        start_time: datetime,
        end_time: datetime,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str,
        vertex_location: str | None,
    ) -> dict[str, object]:
        """
        Create the standard logging object for Vertex passthrough generateContent (streaming and non-streaming)

        """

        response_cost: Final = litellm.completion_cost(
            completion_response=litellm_model_response,
            model=model,
            custom_llm_provider=custom_llm_provider,
            vertex_location=vertex_location,
        )

        kwargs["response_cost"] = response_cost
        kwargs["model"] = model

        # pretty print standard logging object
        verbose_proxy_logger.debug("kwargs= %s", kwargs)

        set_hidden_param(litellm_model_response, "provider_response_id", litellm_model_response.id)
        # set litellm_call_id to logging response object
        litellm_model_response.id = logging_obj.litellm_call_id
        logging_obj.model = litellm_model_response.model or model
        logging_obj.model_call_details["model"] = logging_obj.model
        logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
        return kwargs

    @staticmethod
    def batch_prediction_jobs_handler(
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        **kwargs: object,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Handle batch prediction jobs passthrough logging.
        Creates a managed object for cost tracking when batch job is successfully created.
        """
        import base64

        from litellm._uuid import uuid
        from litellm.llms.vertex_ai.batches.transformation import (
            VertexAIBatchTransformation,
        )

        try:
            _json_response: Final = httpx_response.json()

            # Only handle successful batch job creation (POST requests)
            if httpx_response.status_code == 200 and "name" in _json_response:
                # Transform Vertex AI response to LiteLLM batch format
                litellm_batch_response: Final = (
                    VertexAIBatchTransformation.transform_vertex_ai_batch_response_to_openai_batch_response(
                        response=_json_response
                    )
                )

                # Extract batch ID and model from the response
                batch_id = VertexAIBatchTransformation.get_batch_id_from_vertex_ai_batch_response(_json_response)
                model_name: Final = _json_response.get("model", "unknown")

                # Create unified object ID for tracking
                # Format: base64(litellm_proxy;model_id:{};llm_batch_id:{})
                actual_model_id: Final = VertexPassthroughLoggingHandler.get_actual_model_id_from_router(model_name)

                unified_id_string: Final = SpecialEnums.LITELLM_MANAGED_BATCH_COMPLETE_STR.value.format(
                    actual_model_id, batch_id
                )
                unified_object_id: Final = base64.urlsafe_b64encode(unified_id_string.encode()).decode().rstrip("=")

                # Store the managed object for cost tracking
                # This will be picked up by check_batch_cost polling mechanism
                is_batch_create: Final = is_collection_route(url_route, VERTEX_BATCH_PREDICTION_JOBS_ROUTE)
                VertexPassthroughLoggingHandler._store_batch_managed_object(
                    unified_object_id=unified_object_id,
                    batch_object=litellm_batch_response,
                    model_object_id=batch_id,
                    logging_obj=logging_obj,
                    is_batch_create=is_batch_create,
                    **kwargs,
                )

                # Create a batch job response for logging
                litellm_model_response = ModelResponse()
                litellm_model_response.id = str(uuid.uuid4())
                litellm_model_response.model = model_name
                litellm_model_response.object = "batch_prediction_job"
                litellm_model_response.created = int(start_time.timestamp())

                # Add batch-specific metadata to indicate this is a pending batch job
                litellm_model_response.choices = [
                    Choices(
                        finish_reason="stop",
                        index=0,
                        message={
                            "role": "assistant",
                            "content": f"Batch prediction job {batch_id} created and is pending. Status will be updated when the batch completes.",
                            "tool_calls": None,
                            "function_call": None,
                            "provider_specific_fields": {
                                "batch_job_id": batch_id,
                                "batch_job_state": "JOB_STATE_PENDING",
                                "unified_object_id": unified_object_id,
                            },
                        },
                    )
                ]

                # Set response cost to 0 initially (will be updated when batch completes)
                response_cost: Final = 0.0
                kwargs["response_cost"] = response_cost
                kwargs["model"] = model_name
                kwargs["batch_id"] = batch_id
                kwargs["unified_object_id"] = unified_object_id
                kwargs["batch_job_state"] = "JOB_STATE_PENDING"

                logging_obj.model = model_name
                logging_obj.model_call_details["model"] = model_name
                logging_obj.model_call_details["response_cost"] = response_cost
                logging_obj.model_call_details["batch_id"] = batch_id

                return {
                    "result": litellm_model_response,
                    "kwargs": kwargs,
                }
            else:
                # Handle non-successful responses
                litellm_model_response = ModelResponse()
                litellm_model_response.id = str(uuid.uuid4())
                litellm_model_response.model = "vertex_ai_batch"
                litellm_model_response.object = "batch_prediction_job"
                litellm_model_response.created = int(start_time.timestamp())

                # Add error-specific metadata
                litellm_model_response.choices = [
                    Choices(
                        finish_reason="stop",
                        index=0,
                        message={
                            "role": "assistant",
                            "content": f"Batch prediction job creation failed. Status: {httpx_response.status_code}",
                            "tool_calls": None,
                            "function_call": None,
                            "provider_specific_fields": {
                                "batch_job_state": "JOB_STATE_FAILED",
                                "status_code": httpx_response.status_code,
                            },
                        },
                    )
                ]

                kwargs["response_cost"] = 0.0
                kwargs["model"] = "vertex_ai_batch"
                kwargs["batch_job_state"] = "JOB_STATE_FAILED"

                return {
                    "result": litellm_model_response,
                    "kwargs": kwargs,
                }

        except Exception as e:
            verbose_proxy_logger.error("Error in batch_prediction_jobs_handler: %s", e)
            # Return basic response on error
            litellm_model_response = ModelResponse()
            litellm_model_response.id = str(uuid.uuid4())
            litellm_model_response.model = "vertex_ai_batch"
            litellm_model_response.object = "batch_prediction_job"
            litellm_model_response.created = int(start_time.timestamp())

            # Add error-specific metadata
            litellm_model_response.choices = [
                Choices(
                    finish_reason="stop",
                    index=0,
                    message={
                        "role": "assistant",
                        "content": f"Error creating batch prediction job: {e}",
                        "tool_calls": None,
                        "function_call": None,
                        "provider_specific_fields": {
                            "batch_job_state": "JOB_STATE_FAILED",
                            "error": str(e),
                        },
                    },
                )
            ]

            kwargs["response_cost"] = 0.0
            kwargs["model"] = "vertex_ai_batch"
            kwargs["batch_job_state"] = "JOB_STATE_FAILED"

            return {
                "result": litellm_model_response,
                "kwargs": kwargs,
            }

    @staticmethod
    def _store_batch_managed_object(
        unified_object_id: str,
        batch_object: LiteLLMBatch,
        model_object_id: str,
        logging_obj: LiteLLMLoggingObj,
        is_batch_create: bool,
        **kwargs,
    ) -> None:
        """
        Store batch managed object for cost tracking.
        This will be picked up by the check_batch_cost polling mechanism.

        A poll refreshes the batch status and file object but neither creates the row
        nor writes attribution, so the creating key and its tags are persisted from
        the create alone.
        """
        try:
            # Get the managed files hook from the logging object
            # This is a bit of a hack, but we need access to the proxy logging system
            from litellm.proxy.proxy_server import proxy_logging_obj

            managed_files_hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if managed_files_hook is not None and hasattr(managed_files_hook, "store_unified_object_id"):
                # Create a mock user API key dict for the managed object storage
                from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

                _request_metadata: Final = (kwargs.get("litellm_params", {}) or {}).get("metadata", {}) or {}
                attribution_metadata: Final = cast(  # cast-ok: request metadata is free-form JSON
                    "Mapping[str, object]", _request_metadata
                )

                user_api_key_dict: Final = UserAPIKeyAuth(
                    user_id=_request_metadata.get("user_api_key_user_id", "default-user"),
                    api_key=optional_str(_request_metadata.get("user_api_key")),
                    team_id=_request_metadata.get("user_api_key_team_id"),
                    end_user_id=end_user_id_from_metadata(attribution_metadata),
                    team_alias=None,
                    user_role=LitellmUserRoles.CUSTOMER,  # Use proper enum value
                    user_email=None,
                    max_budget=None,
                    spend=0.0,  # Set to 0.0 instead of None
                    models=[],  # Set to empty list instead of None
                    tpm_limit=None,
                    rpm_limit=None,
                    budget_duration=None,
                    budget_reset_at=None,
                    max_parallel_requests=None,
                    allowed_model_region=None,
                    metadata={},  # Set to empty dict instead of None
                    key_alias=None,
                    permissions={},  # Set to empty dict instead of None
                    model_max_budget={},  # Set to empty dict instead of None
                    model_spend={},  # Set to empty dict instead of None
                )

                # Store the unified object for batch cost tracking
                task: Final = asyncio.create_task(
                    managed_files_hook.store_unified_object_id(
                        unified_object_id=unified_object_id,
                        file_object=batch_object,
                        litellm_parent_otel_span=None,
                        model_object_id=model_object_id,
                        file_purpose="batch",
                        user_api_key_dict=user_api_key_dict,
                        request_tags=request_tags_from_metadata(attribution_metadata),
                        persist_attribution=is_batch_create,
                        create_if_missing=is_batch_create,
                    )
                )
                task.add_done_callback(
                    lambda finished: log_batch_registration_result(
                        finished, "Vertex AI", unified_object_id, model_object_id, is_batch_create
                    )
                )
            else:
                verbose_proxy_logger.warning(
                    "Managed files hook not available, cannot store batch object for cost tracking"
                )

        except Exception as e:
            verbose_proxy_logger.error("Error storing batch managed object: %s", e)

    @staticmethod
    def get_actual_model_id_from_router(model_name: str) -> str:
        from litellm.proxy.proxy_server import llm_router

        if llm_router is not None:
            # Try to find the model in the router by the extracted model name
            extracted_model_name = VertexPassthroughLoggingHandler.extract_model_name_from_vertex_path(model_name)

            model_ids: Final = llm_router.registry().names(extracted_model_name, kind="ids")
            if model_ids and len(model_ids) > 0:
                # Use the first model ID found
                actual_model_id = model_ids[0]
                verbose_proxy_logger.info("Found model ID in router: %s", actual_model_id)
                return actual_model_id
            else:
                # Fallback to constructed model name
                actual_model_id = extracted_model_name
                verbose_proxy_logger.warning("Model not found in router, using constructed name: %s", actual_model_id)
                return actual_model_id
        else:
            # Fallback if router is not available
            extracted_model_name = VertexPassthroughLoggingHandler.extract_model_name_from_vertex_path(model_name)
            verbose_proxy_logger.warning("Router not available, using constructed model name: %s", extracted_model_name)
            return extracted_model_name
