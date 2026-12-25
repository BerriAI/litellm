"""
Vertex AI Live API WebSocket Passthrough Logging Handler

Handles cost tracking and logging for Vertex AI Live API WebSocket passthrough endpoints.
Supports different modalities: text, audio, video, and web search.
"""

from base64 import b64decode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import reduce
from itertools import chain, pairwise
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.cost_calculator import billed_flat_cost
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.vertex_ai.gemini.grounding_requests import GroundingRequests, calculate_grounding_requests
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.base_passthrough_logging_handler import (
    BasePassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_passthrough_logging_handler import (
    PassThroughEndpointLoggingTypedDict,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebsocketUpstreamFrameKind
from litellm.types.utils import (
    CompletionTokensDetailsWrapper,
    CostBreakdown,
    LlmProviders,
    ModelInfo,
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)
from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

_NO_GROUNDING: Final = GroundingRequests(web_search_requests=None, google_maps_grounding_requests=None)

_AGGREGATED_FIELDS: Final = frozenset(
    {
        "promptTokenCount",
        "candidatesTokenCount",
        "totalTokenCount",
        "toolUsePromptTokenCount",
        "promptTokensDetails",
        "candidatesTokensDetails",
    }
)


def _detail_entries(raw: object) -> tuple[Mapping[str, object], ...]:
    """Narrow one turn's ``*TokensDetails`` value to the entries that are actually shaped like one."""
    return tuple(entry for entry in raw if isinstance(entry, Mapping)) if isinstance(raw, Sequence) else ()


def _grounding_metadata(websocket_messages: Sequence[object]) -> tuple[Mapping[str, object], ...]:
    """Collect every ``serverContent.groundingMetadata`` a session emitted.

    Live reports grounding in the server frames, never in ``usageMetadata``, so the per-query
    charge has to be counted here rather than derived from the token totals.
    """
    return tuple(
        metadata
        for message in websocket_messages
        if isinstance(message, Mapping)
        for server_content in (message.get("serverContent"),)
        if isinstance(server_content, Mapping)
        for metadata in (server_content.get("groundingMetadata"),)
        if isinstance(metadata, Mapping)
    )


def _turns(websocket_messages: Sequence[object]) -> tuple[tuple[object, ...], ...]:
    """Split a session at every ``usageMetadata`` frame; frames after the last one never got their usage."""
    closes: Final = tuple(
        index + 1
        for index, message in enumerate(websocket_messages)
        if isinstance(message, Mapping) and isinstance(message.get("usageMetadata"), dict)
    )
    return tuple(tuple(websocket_messages[start:end]) for start, end in pairwise((0, *closes)))


def vertex_ai_live_frame_kind(frame: Mapping[str, object]) -> WebsocketUpstreamFrameKind:
    return "ends_turn" if isinstance(frame.get("usageMetadata"), dict) else "relayed"


def _session_grounding_requests(websocket_messages: Sequence[object]) -> GroundingRequests:
    per_turn: Final = tuple(
        calculate_grounding_requests(_grounding_metadata(turn)) for turn in _turns(websocket_messages)
    )
    web_search_requests: Final = sum(requests.web_search_requests or 0 for requests in per_turn)
    google_maps_grounding_requests: Final = sum(requests.google_maps_grounding_requests or 0 for requests in per_turn)
    return GroundingRequests(
        web_search_requests=web_search_requests or None,
        google_maps_grounding_requests=google_maps_grounding_requests or None,
    )


FORWARDED_LIVE_AUDIO_KWARG: Final = "vertex_ai_live_forwarded_audio"
SESSION_FIXED_MARGIN_BILLED_KWARG: Final = "vertex_ai_live_session_fixed_margin_billed"
LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: Final = "vertex_ai_live_transcription_usage_status"
LIVE_TRANSCRIPTION_UNAVAILABLE_REASON_KEY: Final = "vertex_ai_live_transcription_usage_unavailable_reason"
LIVE_TRANSCRIPTION_AUDIO_SECONDS_KEY: Final = "vertex_ai_live_transcription_forwarded_audio_seconds"
_PCM16_BYTES_PER_SAMPLE: Final = 2
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")


@dataclass(frozen=True, slots=True)
class MeasuredLiveAudio:
    seconds: float


@dataclass(frozen=True, slots=True)
class UnmeasurableLiveAudio:
    pass


ForwardedLiveAudio: TypeAlias = MeasuredLiveAudio | UnmeasurableLiveAudio
NO_FORWARDED_LIVE_AUDIO: Final = MeasuredLiveAudio(seconds=0.0)
_UNMEASURABLE_LIVE_AUDIO: Final = UnmeasurableLiveAudio()


def combined_live_audio(total: ForwardedLiveAudio, more: ForwardedLiveAudio) -> ForwardedLiveAudio:
    match total, more:
        case MeasuredLiveAudio(seconds=total_seconds), MeasuredLiveAudio(seconds=more_seconds):
            return MeasuredLiveAudio(seconds=total_seconds + more_seconds)
        case _:
            return _UNMEASURABLE_LIVE_AUDIO


def _field(message: Mapping[str, object], camel_name: str, snake_name: str) -> object:
    return message.get(camel_name, message.get(snake_name))


def _pcm16_sample_rate(mime_type: str) -> int | None:
    """Live reads ``audio/pcm;rate=N`` as 16-bit mono PCM at N Hz. Without a declared rate the duration is unknown."""
    media_type, *parameters = (part.strip().lower() for part in mime_type.split(";"))
    if media_type != "audio/pcm" or len(parameters) != 1:
        return None
    name, _, rate = parameters[0].partition("=")
    digits: Final = rate.strip()
    if name.strip() != "rate" or not (digits.isascii() and digits.isdecimal()) or len(digits) > 6:
        return None
    return int(digits) or None


def _blob_audio(blob: object) -> ForwardedLiveAudio:
    fields: Final = as_str_mapping(blob)
    if fields is None:
        return _UNMEASURABLE_LIVE_AUDIO
    mime_type: Final = _field(fields, "mimeType", "mime_type")
    if isinstance(mime_type, str) and not mime_type.strip().lower().startswith("audio/"):
        return NO_FORWARDED_LIVE_AUDIO
    sample_rate: Final = _pcm16_sample_rate(mime_type) if isinstance(mime_type, str) else None
    data: Final = fields.get("data")
    if sample_rate is None or not isinstance(data, str):
        return _UNMEASURABLE_LIVE_AUDIO
    try:
        byte_count: Final = len(b64decode(data.translate(_URL_SAFE_TO_STANDARD_BASE64), validate=True))
    except ValueError:
        return _UNMEASURABLE_LIVE_AUDIO
    return MeasuredLiveAudio(seconds=(byte_count // _PCM16_BYTES_PER_SAMPLE) / sample_rate)


def _mappings(value: object) -> tuple[Mapping[str, object], ...]:
    return tuple(mapping for item in as_object_list(value) or () if (mapping := as_str_mapping(item)) is not None)


def _inline_data(parts: Sequence[Mapping[str, object]]) -> tuple[object, ...]:
    return tuple(blob for part in parts if (blob := _field(part, "inlineData", "inline_data")) is not None)


def _audio_blobs(message: Mapping[str, object]) -> tuple[object, ...]:
    realtime_input: Final = as_str_mapping(_field(message, "realtimeInput", "realtime_input")) or {}
    realtime_audio: Final = realtime_input.get("audio")
    client_content: Final = as_str_mapping(_field(message, "clientContent", "client_content")) or {}
    turn_parts: Final = tuple(
        chain.from_iterable(_mappings(turn.get("parts")) for turn in _mappings(client_content.get("turns")))
    )
    return (
        *(() if realtime_audio is None else (realtime_audio,)),
        *(as_object_list(_field(realtime_input, "mediaChunks", "media_chunks")) or ()),
        *_inline_data(turn_parts),
    )


def live_audio_of_client_frame(frame: str | bytes) -> ForwardedLiveAudio:
    """The audio a ``realtimeInput`` or ``clientContent`` client frame carries, read from its declared PCM format
    and never kept. Metering must never interrupt the relay, so any failure reads as unmeasurable audio"""
    try:
        message: Final = loads_json_object(frame)
        return (
            NO_FORWARDED_LIVE_AUDIO
            if message is None
            else reduce(combined_live_audio, map(_blob_audio, _audio_blobs(message)), NO_FORWARDED_LIVE_AUDIO)
        )
    except Exception:  # noqa: BLE001  # an observer of forwarded frames must not close the socket it observes
        return _UNMEASURABLE_LIVE_AUDIO


def _forwarded_audio_seconds(forwarded_audio: object) -> float | str:
    """The forwarded seconds, or why there are none to price"""
    match forwarded_audio:
        case MeasuredLiveAudio(seconds=seconds) if seconds > 0:
            return seconds
        case MeasuredLiveAudio():
            return "no_forwarded_audio"
        case UnmeasurableLiveAudio():
            return "unmeasurable_audio"
        case _:
            return "audio_not_metered"


def _with_spend_logs_metadata(litellm_params: object, fields: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = as_str_mapping(litellm_params) or {}
    buckets: Final = tuple(
        bucket for bucket in ("litellm_metadata", "metadata") if isinstance(params.get(bucket), dict)
    ) or ("metadata",)
    return {
        **params,
        **{bucket: _bucket_with_spend_logs_metadata(params.get(bucket), fields) for bucket in buckets},
    }


def _bucket_with_spend_logs_metadata(bucket: object, fields: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = as_str_mapping(bucket) or {}
    spend_logs_metadata: Final = as_str_mapping(metadata.get("spend_logs_metadata")) or {}
    return {**metadata, "spend_logs_metadata": {**fields, **spend_logs_metadata}}


def _record_transcription_usage(logging_obj: LiteLLMLoggingObj, fields: Mapping[str, object]) -> None:
    """Stamped where SpendLogs and the standard logging payload read ``spend_logs_metadata`` from"""
    logging_obj.model_call_details["litellm_params"] = _with_spend_logs_metadata(  # rebind-ok: logging reads it
        logging_obj.model_call_details.get("litellm_params"), fields
    )


_SummedField: TypeAlias = Literal[
    "input_cost",
    "output_cost",
    "tool_usage_cost",
    "cache_read_cost",
    "cache_creation_cost",
    "reasoning_cost",
    "original_cost",
    "discount_amount",
    "margin_fixed_amount",
    "margin_total_amount",
]


def _summed(breakdowns: Sequence[CostBreakdown], field: _SummedField) -> float | None:
    values: Final = tuple(value for breakdown in breakdowns if (value := breakdown.get(field)) is not None)
    return sum(values) if values else None


class VertexAILivePassthroughLoggingHandler(BasePassthroughLoggingHandler):
    """
    Handles cost tracking and logging for Vertex AI Live API WebSocket passthrough.

    Supports:
    - Text tokens (input/output)
    - Audio tokens (input/output)
    - Video tokens (input/output)
    - Web search requests
    - Tool use tokens
    """

    def _build_complete_streaming_response(self, *args: object, **kwargs: object):
        """Not applicable for WebSocket passthrough."""
        return

    def get_provider_config(self, model: str):
        """Return Vertex AI provider configuration."""
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            VertexGeminiConfig,
        )

        return VertexGeminiConfig()

    @property
    def llm_provider_name(self) -> LlmProviders:
        """Return the LLM provider name."""
        return LlmProviders.VERTEX_AI

    @staticmethod
    def _resolve_detail_counts(
        details: Sequence[Mapping[str, object]],
        declared_total: object,
    ) -> tuple[tuple[str, int], ...]:
        """
        Pair each of one turn's ``*TokensDetails`` entries with its token count.

        Live sometimes names the modality that carries the rest of a turn without a
        ``tokenCount``, and reading the absent key as zero drops those tokens from the
        breakdown, so real audio ends up priced as text. A lone unpriced entry therefore takes
        whatever the turn's declared count leaves over. Two or more cannot be told apart, so
        they are left out and the cost calculator charges the remainder as text.
        """
        priced: Final = tuple(
            (str(detail.get("modality", "TEXT")), count)
            for detail in details
            if isinstance(count := detail.get("tokenCount"), int)
        )
        unpriced: Final = tuple(
            str(detail.get("modality", "TEXT")) for detail in details if not isinstance(detail.get("tokenCount"), int)
        )
        if len(unpriced) != 1 or not isinstance(declared_total, int):
            return priced
        residual: Final = declared_total - sum(count for _, count in priced)
        return priced if residual <= 0 else (*priced, (unpriced[0], residual))

    @staticmethod
    def _sum_by_modality(counts: Sequence[tuple[str, int]]) -> Mapping[str, int]:
        """Total the (modality, tokenCount) pairs of one or more turns per modality."""
        return MappingProxyType({modality: sum(c for m, c in counts if m == modality) for modality, _ in counts})

    @staticmethod
    def _merged_modality_totals(
        snapshots: Sequence[Mapping[str, object]],
        count_key: str,
        details_key: str,
    ) -> Mapping[str, int]:
        """Total every turn's per-modality counts, so the breakdown adds up the way the totals do."""
        return VertexAILivePassthroughLoggingHandler._sum_by_modality(
            tuple(
                chain.from_iterable(
                    VertexAILivePassthroughLoggingHandler._resolve_detail_counts(
                        _detail_entries(snapshot.get(details_key)), snapshot.get(count_key)
                    )
                    for snapshot in snapshots
                )
            )
        )

    @staticmethod
    def _extract_usage_metadata_from_websocket_messages(
        websocket_messages: Sequence[object],
    ) -> dict[str, object] | None:
        """
        Extract and aggregate usage metadata from a list of WebSocket messages.

        Live emits one ``usageMetadata`` per turn and Google charges per turn for every token in
        the session context window, which is the current turn's tokens plus all accumulated
        tokens from previous turns, so the turns add up rather than restating each other. See
        the Live API note under https://cloud.google.com/vertex-ai/generative-ai/pricing.

        Args:
            websocket_messages: List of WebSocket messages from the Live API

        Returns:
            Dictionary containing aggregated usage metadata, or None if not found
        """
        snapshots: Final = tuple(
            metadata
            for message in websocket_messages
            if isinstance(message, Mapping)
            for metadata in (message.get("usageMetadata"),)
            if isinstance(metadata, dict)
        )

        if not snapshots:
            return None

        prompt_totals: Final = VertexAILivePassthroughLoggingHandler._merged_modality_totals(
            snapshots, "promptTokenCount", "promptTokensDetails"
        )
        candidate_totals: Final = VertexAILivePassthroughLoggingHandler._merged_modality_totals(
            snapshots, "candidatesTokenCount", "candidatesTokensDetails"
        )
        return {
            **{key: value for key, value in snapshots[0].items() if key not in _AGGREGATED_FIELDS},
            "promptTokenCount": sum(snapshot.get("promptTokenCount", 0) for snapshot in snapshots),
            "candidatesTokenCount": sum(snapshot.get("candidatesTokenCount", 0) for snapshot in snapshots),
            "totalTokenCount": sum(snapshot.get("totalTokenCount", 0) for snapshot in snapshots),
            "toolUsePromptTokenCount": sum(snapshot.get("toolUsePromptTokenCount", 0) for snapshot in snapshots),
            "promptTokensDetails": [
                {"modality": modality, "tokenCount": count} for modality, count in prompt_totals.items() if count > 0
            ],
            "candidatesTokensDetails": [
                {"modality": modality, "tokenCount": count} for modality, count in candidate_totals.items() if count > 0
            ],
        }

    @staticmethod
    def _create_usage_object_from_metadata(
        usage_metadata: dict,
        model: str,
        grounding_requests: GroundingRequests = _NO_GROUNDING,
    ) -> Usage:
        """
        Create a LiteLLM Usage object from Live API usage metadata.

        Args:
            usage_metadata: Usage metadata from the Live API response
            model: The model name
            grounding_requests: The Search and Maps grounding requests summed over the session's
                turns, matching the per-turn charge

        Returns:
            LiteLLM Usage object
        """
        prompt_by_modality: Final = VertexAILivePassthroughLoggingHandler._sum_by_modality(
            VertexAILivePassthroughLoggingHandler._resolve_detail_counts(
                _detail_entries(usage_metadata.get("promptTokensDetails")), usage_metadata.get("promptTokenCount")
            )
        )
        candidates_by_modality: Final = VertexAILivePassthroughLoggingHandler._sum_by_modality(
            VertexAILivePassthroughLoggingHandler._resolve_detail_counts(
                _detail_entries(usage_metadata.get("candidatesTokensDetails")),
                usage_metadata.get("candidatesTokenCount"),
            )
        )

        prompt_tokens: Final = usage_metadata.get("promptTokenCount", 0) or sum(prompt_by_modality.values())
        completion_tokens: Final = usage_metadata.get("candidatesTokenCount", 0) or sum(candidates_by_modality.values())

        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=usage_metadata.get("totalTokenCount", 0) or (prompt_tokens + completion_tokens),
            prompt_tokens_details=PromptTokensDetailsWrapper(
                text_tokens=prompt_by_modality.get("TEXT"),
                audio_tokens=prompt_by_modality.get("AUDIO"),
                image_tokens=prompt_by_modality.get("IMAGE"),
                video_tokens=prompt_by_modality.get("VIDEO"),
                tool_use_tokens=usage_metadata.get("toolUsePromptTokenCount") or None,
                web_search_requests=grounding_requests.web_search_requests,
                google_maps_grounding_requests=grounding_requests.google_maps_grounding_requests,
            ),
            completion_tokens_details=CompletionTokensDetailsWrapper(
                text_tokens=candidates_by_modality.get("TEXT"),
                audio_tokens=candidates_by_modality.get("AUDIO"),
                image_tokens=candidates_by_modality.get("IMAGE"),
                video_tokens=candidates_by_modality.get("VIDEO"),
            ),
        )

    def _session_usage(self, websocket_messages: Sequence[object], model: str) -> Usage | None:
        usage_metadata: Final = self._extract_usage_metadata_from_websocket_messages(websocket_messages)
        if usage_metadata is None:
            return None
        return self._create_usage_object_from_metadata(
            usage_metadata=usage_metadata,
            grounding_requests=_session_grounding_requests(websocket_messages),
            model=model,
        )

    def _turn_cost(
        self,
        turn: Sequence[object],
        model: str,
        logging_obj: LiteLLMLoggingObj,
    ) -> tuple[float, CostBreakdown] | None:
        usage: Final = self._session_usage(turn, model)
        if usage is None:
            return None
        cost: Final = logging_obj.response_cost_calculator(
            result=ModelResponse(model=model, usage=usage),
            litellm_model_name=model,
        )
        if cost is None:
            return None
        breakdown: Final = logging_obj.cost_breakdown
        return None if breakdown is None else (cost, breakdown)

    def _session_cost(
        self,
        websocket_messages: Sequence[object],
        model: str,
        logging_obj: LiteLLMLoggingObj,
        fixed_margin_billed: bool,
    ) -> float | None:
        """Price each turn on its own tokens and grounding, so two grounded turns pay the query fee twice.

        The fixed cost margin is a flat per-request fee, so a session carries it once, on its first spend row,
        rather than once per turn.
        """
        turn_costs: Final = tuple(self._turn_cost(turn, model, logging_obj) for turn in _turns(websocket_messages))
        priced: Final = tuple(turn_cost for turn_cost in turn_costs if turn_cost is not None)
        if not priced or len(priced) != len(turn_costs):
            return None
        breakdowns: Final = tuple(breakdown for _, breakdown in priced)
        first: Final = breakdowns[0]
        fixed_margin: Final = first.get("margin_fixed_amount") or 0.0
        charged_fixed_margin: Final = 0.0 if fixed_margin_billed else fixed_margin
        duplicated_fixed_margin: Final = fixed_margin * len(priced) - charged_fixed_margin
        total_cost: Final = sum(cost for cost, _ in priced) - duplicated_fixed_margin
        summed_margin_total: Final = _summed(breakdowns, "margin_total_amount")
        margin_total_amount: Final = (
            None if summed_margin_total is None else summed_margin_total - duplicated_fixed_margin
        )
        logging_obj.set_cost_breakdown(
            input_cost=_summed(breakdowns, "input_cost") or 0.0,
            output_cost=_summed(breakdowns, "output_cost") or 0.0,
            total_cost=total_cost,
            cost_for_built_in_tools_cost_usd_dollar=_summed(breakdowns, "tool_usage_cost") or 0.0,
            original_cost=_summed(breakdowns, "original_cost"),
            discount_percent=first.get("discount_percent"),
            discount_amount=_summed(breakdowns, "discount_amount"),
            margin_percent=first.get("margin_percent"),
            margin_fixed_amount=None if first.get("margin_fixed_amount") is None else charged_fixed_margin,
            margin_total_amount=margin_total_amount,
            cache_read_cost=_summed(breakdowns, "cache_read_cost"),
            cache_creation_cost=_summed(breakdowns, "cache_creation_cost"),
            reasoning_cost=_summed(breakdowns, "reasoning_cost"),
            service_tier=first.get("service_tier"),
            data_residency=first.get("data_residency"),
            vertex_location=first.get("vertex_location"),
        )
        return total_cost

    def _record_transcription_without_usage(
        self,
        forwarded_audio: object,
        model_info: ModelInfo,
        model: str,
        logging_obj: LiteLLMLoggingObj,
    ) -> None:
        """Charge a transcription session the provider reported no usage for by the PCM audio forwarded to it, and
        record either that duration or why the usage is unavailable. The cost rides on the logging object, as for
        every pass-through whose body stays the generic response, so the logged result is unchanged"""
        seconds: Final = _forwarded_audio_seconds(forwarded_audio)
        cost_per_second: Final = model_info.get("input_cost_per_second")
        if isinstance(seconds, str) or cost_per_second is None:
            _record_transcription_usage(
                logging_obj,
                {
                    LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: "unavailable",
                    LIVE_TRANSCRIPTION_UNAVAILABLE_REASON_KEY: seconds
                    if isinstance(seconds, str)
                    else "no_per_second_price",
                },
            )
            return
        logging_obj.model_call_details["response_cost"] = billed_flat_cost(  # rebind-ok: success logging reads it
            base_cost=seconds * cost_per_second,
            custom_llm_provider=self.llm_provider_name.value,
            model=model,
            litellm_logging_obj=logging_obj,
        )
        _record_transcription_usage(
            logging_obj,
            {
                LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: "forwarded_audio_duration",
                LIVE_TRANSCRIPTION_AUDIO_SECONDS_KEY: seconds,
            },
        )

    def _record_session_without_usage(
        self, forwarded_audio: object, model: str, logging_obj: LiteLLMLoggingObj
    ) -> None:
        model_info: Final = lookup_model_info_for_registration(model, self.llm_provider_name.value)
        if isinstance(model_info, ModelInfoLookupMiss) or model_info.get("mode") != "audio_transcription":
            return
        self._record_transcription_without_usage(forwarded_audio, model_info, model, logging_obj)

    def vertex_ai_live_passthrough_handler(
        self,
        websocket_messages: Sequence[object],
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        start_time: datetime,
        end_time: datetime,
        request_body: Mapping[str, object],
        **kwargs: object,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Handle cost tracking and logging for Vertex AI Live API WebSocket passthrough.

        Args:
            websocket_messages: List of WebSocket messages from the Live API
            logging_obj: LiteLLM logging object
            url_route: The URL route that was called
            start_time: Request start time
            end_time: Request end time
            request_body: The original request body
            **kwargs: Additional keyword arguments

        Returns:
            Dictionary containing the result and kwargs for logging
        """
        forwarded_audio: Final = kwargs.get(FORWARDED_LIVE_AUDIO_KWARG)
        fixed_margin_billed: Final = kwargs.get(SESSION_FIXED_MARGIN_BILLED_KWARG) is True
        logged_kwargs: Final = {
            key: value
            for key, value in kwargs.items()
            if key not in (FORWARDED_LIVE_AUDIO_KWARG, SESSION_FIXED_MARGIN_BILLED_KWARG)
        }
        try:
            # Extract model from request body or kwargs
            requested_model: Final = logged_kwargs.get("model")
            model: Final = (
                requested_model if isinstance(requested_model, str) else "gemini-2.0-flash-live-preview-04-09"
            )
            custom_llm_provider: Final = logged_kwargs.get("custom_llm_provider", "vertex_ai")
            verbose_proxy_logger.debug(
                "Vertex AI Live API model: %s, custom_llm_provider: %s", model, custom_llm_provider
            )

            usage: Final = self._session_usage(websocket_messages, model)

            if usage is None:
                verbose_proxy_logger.warning("No usage metadata found in Vertex AI Live API WebSocket messages")
                self._record_session_without_usage(forwarded_audio, model, logging_obj)
                return {
                    "result": None,
                    "kwargs": logged_kwargs,
                }

            response_cost: Final = self._session_cost(websocket_messages, model, logging_obj, fixed_margin_billed)

            # Create a mock ModelResponse for standard logging
            litellm_model_response: Final = ModelResponse(
                id=f"vertex-ai-live-{start_time.timestamp()}",
                object="chat.completion",
                created=int(start_time.timestamp()),
                model=model,
                usage=usage,
                choices=[],
            )
            if response_cost is not None:
                litellm_model_response._hidden_params["response_cost"] = response_cost  # pyright: ignore[reportPrivateUsage]  # the logger reads the cost off the response's hidden params; the constructor's hidden_params kwarg is reset by pydantic

            # Safely log the model name: only allow known safe formats, redact otherwise.
            import re

            allowed_pattern: Final = re.compile(r"^[A-Za-z0-9._\-:]+$")
            safe_model: Final = model if allowed_pattern.match(model) else "[REDACTED]"
            verbose_proxy_logger.debug(
                "Vertex AI Live API passthrough cost tracking - Model: %s, "
                "Prompt tokens: %s %s, Completion tokens: %s %s",
                safe_model,
                usage.prompt_tokens,
                usage.prompt_tokens_details,
                usage.completion_tokens,
                usage.completion_tokens_details,
            )

            return {
                "result": litellm_model_response,
                "kwargs": {**logged_kwargs, "model": model, "custom_llm_provider": custom_llm_provider},
            }

        except Exception as e:
            verbose_proxy_logger.error("Error in Vertex AI Live API passthrough handler: %s", e)
            return {
                "result": None,
                "kwargs": logged_kwargs,
            }
