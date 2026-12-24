from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from itertools import accumulate
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, ValidationError

import litellm
from litellm.constants import (
    OPENAI_LIVE_TERMINAL_RESPONSE_EVENT_TYPES,
    REALTIME_METERED_USAGE_KEY,
    REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY,
    ZOOM_AI_BYOL_LLM_KEY,
)
from litellm.cost.shared.model_info import lookup_model_info_or_none as _lookup_model_info_or_none
from litellm.cost.shared.model_info import model_info_for_cost as _cost_map_model_info
from litellm.cost.shared.model_resolution import cost_map_entry_prices_anything
from litellm.cost.shared.receipt import store_cost_breakdown_in_logging_obj as _store_cost_breakdown_in_logging_obj
from litellm.cost.shared.response_usage import attribute_value as _attribute_value
from litellm.cost.shared.response_usage import get_usage_object
from litellm.cost.shared.rust_routes import rust_session_meter_cost, rust_token_kind_cost
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.transcription.calculator import ADDON_PRICING_MODELS as _ADDON_PRICING_MODELS
from litellm.cost.transcription.pricing import first_declared_transcription_rate as _first_declared_transcription_rate
from litellm.cost.transcription.pricing import transcription_usage_cost as _transcription_usage_cost
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds, realtime_speech_characters
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.llms.base import CachedTokensDetails, LiteLLMBaseModel
from litellm.types.llms.openai import OpenAIRealtimeStreamList, OpenAIRealtimeStreamResponseBaseObject
from litellm.types.llms.xai import RealtimeMeteredUsage
from litellm.types.utils import (
    LiteLLMRealtimeStreamLoggingObject,
    LlmProviders,
    ModelInfo,
    PromptTokensDetailsWrapper,
    Usage,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


def _summable_prompt_token_fields(prompt_tokens_details: BaseModel) -> list[str]:
    field_names: Final = list(type(prompt_tokens_details).model_fields)
    if getattr(prompt_tokens_details, "cache_write_tokens", None) is None:
        return field_names
    return [attr for attr in field_names if attr != "cache_creation_tokens"]


def _combine_cached_tokens_details(
    current: CachedTokensDetails | None, new: CachedTokensDetails
) -> CachedTokensDetails:
    def _sum_optional(current_value: int | None, new_value: int | None) -> int | None:
        if current_value is None and new_value is None:
            return None
        return (current_value or 0) + (new_value or 0)

    return CachedTokensDetails(
        text_tokens=_sum_optional(current.text_tokens if current is not None else None, new.text_tokens),
        audio_tokens=_sum_optional(current.audio_tokens if current is not None else None, new.audio_tokens),
        image_tokens=_sum_optional(current.image_tokens if current is not None else None, new.image_tokens),
    )


def _combine_prompt_tokens_details(
    current: PromptTokensDetailsWrapper | None, new: PromptTokensDetailsWrapper
) -> PromptTokensDetailsWrapper:
    base: Final = current if current is not None else PromptTokensDetailsWrapper()
    base_values: Final = MappingProxyType(
        {attr: getattr(base, attr) for attr in type(base).model_fields if hasattr(base, attr)}
    )
    summed: Final = MappingProxyType(
        {
            attr: (getattr(base, attr, 0) or 0) + (getattr(new, attr) or 0)
            for attr in _summable_prompt_token_fields(new)
            if hasattr(new, attr) and isinstance(getattr(new, attr) or 0, (int, float))
        }
    )
    new_cached_tokens_details: Final = getattr(new, "cached_tokens_details", None)
    cached_tokens_details: Final = (
        _combine_cached_tokens_details(getattr(base, "cached_tokens_details", None), new_cached_tokens_details)
        if isinstance(new_cached_tokens_details, CachedTokensDetails)
        else getattr(base, "cached_tokens_details", None)
    )
    return PromptTokensDetailsWrapper(
        **MappingProxyType({**base_values, **summed, "cached_tokens_details": cached_tokens_details})
    )


class BaseTokenUsageProcessor:
    @staticmethod
    def combine_usage_objects(usage_objects: list[Usage]) -> Usage:
        """
        Combine multiple Usage objects into a single Usage object, checking model keys for nested values.
        """
        from litellm.types.utils import (
            CompletionTokensDetailsWrapper,
            Usage,
        )

        combined: Final = Usage()

        # Sum basic token counts
        for usage in usage_objects:
            # Handle direct attributes by checking what exists in the model
            for attr in dir(usage):
                if not attr.startswith("_") and not callable(_attribute_value(usage, attr)):
                    current_val = getattr(combined, attr, 0)
                    new_val = getattr(usage, attr, 0)
                    if (
                        new_val is not None
                        and isinstance(new_val, (int, float))
                        and isinstance(current_val, (int, float))
                    ):
                        setattr(combined, attr, current_val + new_val)
            if hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details:
                combined.prompt_tokens_details = _combine_prompt_tokens_details(
                    getattr(combined, "prompt_tokens_details", None), usage.prompt_tokens_details
                )

            # Handle nested completion_tokens_details
            if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
                if not hasattr(combined, "completion_tokens_details") or not combined.completion_tokens_details:
                    combined.completion_tokens_details = CompletionTokensDetailsWrapper()

                # Check what keys exist in the model's completion_tokens_details
                # Access model_fields on the class, not the instance, to avoid Pydantic 2.11+ deprecation warnings
                for attr in type(usage.completion_tokens_details).model_fields:
                    if not attr.startswith("_") and not callable(
                        _attribute_value(usage.completion_tokens_details, attr)
                    ):
                        current_val = getattr(combined.completion_tokens_details, attr, 0) or 0
                        new_val = getattr(usage.completion_tokens_details, attr, 0) or 0
                        if isinstance(new_val, (int, float)):
                            setattr(
                                combined.completion_tokens_details,
                                attr,
                                current_val + new_val,
                            )

        return combined


class RealtimeAPITokenUsageProcessor(BaseTokenUsageProcessor):
    @staticmethod
    def collect_usage_from_realtime_stream_results(
        results: OpenAIRealtimeStreamList,
    ) -> list[Usage]:
        """
        Collect usage from realtime stream results
        """
        response_done_events: Final[list[OpenAIRealtimeStreamResponseBaseObject]] = cast(
            list[OpenAIRealtimeStreamResponseBaseObject],
            [result for result in results if result["type"] == "response.done"],
        )
        usage_objects: Final[list[Usage]] = []
        for result in response_done_events:
            usage_object = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(
                result["response"].get("usage", {})
            )
            usage_objects.append(usage_object)
        return usage_objects

    @staticmethod
    def collect_and_combine_usage_from_realtime_stream_results(
        results: OpenAIRealtimeStreamList,
    ) -> Usage:
        """
        Collect and combine usage from realtime stream results
        """
        collected_usage_objects = RealtimeAPITokenUsageProcessor.collect_usage_from_realtime_stream_results(results)
        combined_usage_object: Final = RealtimeAPITokenUsageProcessor.combine_usage_objects(collected_usage_objects)
        return combined_usage_object

    @staticmethod
    def create_logging_realtime_object(
        usage: Usage, results: OpenAIRealtimeStreamList
    ) -> LiteLLMRealtimeStreamLoggingObject:
        translated_input_seconds, _ = _translation_session_seconds(results)
        characters: Final = sum(map(realtime_speech_characters, results))
        return LiteLLMRealtimeStreamLoggingObject(
            usage=usage.model_copy(update={"input_characters": characters})
            if characters
            else usage.model_copy(update={"seconds": translated_input_seconds})
            if translated_input_seconds > 0
            else usage,
            results=results,
        )


_RESPONSES_WS_BILLABLE_EVENT_TYPES: Final = frozenset({"response.completed", "response.incomplete", "response.failed"})


class _ResponsesWsEventResponse(LiteLLMBaseModel):
    id: str | None = None
    usage: Mapping[str, object] | None = None
    service_tier: str | None = None


class _ResponsesWsEvent(LiteLLMBaseModel):
    type: str = ""
    response: _ResponsesWsEventResponse | None = None


def _billable_responses_ws_events(
    results: Sequence[Mapping[str, object]],
) -> tuple[tuple[Mapping[str, object], _ResponsesWsEventResponse], ...]:
    return tuple(
        (result, event.response)
        for result in results
        if (event := _ResponsesWsEvent.model_validate(result)).type in _RESPONSES_WS_BILLABLE_EVENT_TYPES
        and event.response is not None
        and event.response.usage is not None
    )


class ResponsesWebSocketTokenUsageProcessor(BaseTokenUsageProcessor):
    @staticmethod
    def collect_usage_from_responses_ws_results(
        results: Sequence[Mapping[str, object]],
    ) -> tuple[Usage, ...]:
        return tuple(
            ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response.usage)
            for _, response in _billable_responses_ws_events(results)
            if response.usage is not None
        )

    @staticmethod
    def partition_results_by_service_tier(
        results: Sequence[Mapping[str, object]],
    ) -> Mapping[str | None, tuple[Mapping[str, object], ...]]:
        billable: Final = _billable_responses_ws_events(results)
        tiers: Final = dict.fromkeys(response.service_tier for _, response in billable)
        return MappingProxyType(
            {tier: tuple(result for result, response in billable if response.service_tier == tier) for tier in tiers}
        )

    @staticmethod
    def collect_and_combine_usage_from_responses_ws_results(
        results: Sequence[Mapping[str, object]],
    ) -> Usage:
        collected_usage_objects: Final = ResponsesWebSocketTokenUsageProcessor.collect_usage_from_responses_ws_results(
            results
        )
        return ResponsesWebSocketTokenUsageProcessor.combine_usage_objects(list(collected_usage_objects))

    @staticmethod
    def response_id_from_responses_ws_results(results: Sequence[Mapping[str, object]]) -> str | None:
        response_ids: Final = tuple(
            response.id for _, response in _billable_responses_ws_events(results) if response.id
        )
        return response_ids[-1] if response_ids else None

    @staticmethod
    def create_logging_object(
        results: Sequence[Mapping[str, object]], litellm_model_name: str | None = None
    ) -> LiteLLMRealtimeStreamLoggingObject:
        tier_partition: Final = ResponsesWebSocketTokenUsageProcessor.partition_results_by_service_tier(results)
        logging_object: Final = LiteLLMRealtimeStreamLoggingObject(
            id=ResponsesWebSocketTokenUsageProcessor.response_id_from_responses_ws_results(results),
            usage=ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(results),
            results=cast(OpenAIRealtimeStreamList, list(results)),  # cast-ok: raw WS frames, unvalidated field
            service_tier=next(iter(tier_partition)) if len(tier_partition) == 1 else None,
        )
        if litellm_model_name is not None:
            logging_object.hidden_params = {"litellm_model_name": litellm_model_name}
        return logging_object


_TRANSCRIPTION_COMPLETED_EVENT_TYPE: Final = "conversation.item.input_audio_transcription.completed"


_TRANSLATION_CLOSED_EVENT_TYPE: Final = "session.closed"


def split_responses_ws_logging_object_by_service_tier(
    completion_response: LiteLLMRealtimeStreamLoggingObject,
) -> tuple[LiteLLMRealtimeStreamLoggingObject, ...] | None:
    partition: Final = ResponsesWebSocketTokenUsageProcessor.partition_results_by_service_tier(
        cast(Sequence[Mapping[str, object]], completion_response.results)
    )
    if len(partition) <= 1:
        return None
    return tuple(
        LiteLLMRealtimeStreamLoggingObject(
            results=cast(OpenAIRealtimeStreamList, list(group)),
            usage=ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(group),
            service_tier=tier,
        )
        for tier, group in partition.items()
    )


def responses_ws_cost_by_service_tier(
    completion_response: LiteLLMRealtimeStreamLoggingObject,
    price_tier_part: Callable[[LiteLLMRealtimeStreamLoggingObject], float],
) -> float | None:
    tier_parts: Final = split_responses_ws_logging_object_by_service_tier(completion_response)
    if tier_parts is None:
        return None
    return sum(price_tier_part(part) for part in tier_parts)


class _LiveResponsePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | None = None
    model: str | None = None
    usage: Mapping[str, object] | None = None


class _LiveResponseEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    response: _LiveResponsePayload | None = None


class _LiveResponseEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    event: _LiveResponseEvent | None = None


def _live_response_payload(result: Mapping[str, object]) -> _LiveResponsePayload | None:
    try:
        envelope: Final = _LiveResponseEnvelope.model_validate(result)
    except ValidationError:
        return None
    if (
        envelope.type != "response.event"
        or envelope.event is None
        or envelope.event.type not in OPENAI_LIVE_TERMINAL_RESPONSE_EVENT_TYPES
        or envelope.event.response is None
        or envelope.event.response.usage is None
    ):
        return None
    return envelope.event.response


def _unique_live_response_payloads(results: Sequence[Mapping[str, object]]) -> tuple[_LiveResponsePayload, ...]:
    response_payloads: Final = tuple(
        response for result in results if (response := _live_response_payload(result)) is not None
    )
    first_payload_by_id: Final = {
        response.id: response for response in reversed(response_payloads) if response.id is not None
    }
    return tuple(reversed(first_payload_by_id.values()))


def _live_session_model(result: Mapping[str, object]) -> str | None:
    session: Final = as_str_mapping(result.get("session"))
    if session is None:
        return None
    model: Final = session.get("model")
    return model if isinstance(model, str) else None


def _live_usage_seconds(result: Mapping[str, object]) -> float | None:
    usage: Final = as_str_mapping(result.get("usage"))
    if usage is None:
        return None
    seconds: Final = usage.get("seconds")
    if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds):
        return float(seconds)
    return None


def _last_live_usage_seconds(results: Sequence[Mapping[str, object]], event_type: str) -> float | None:
    return next(
        (
            seconds
            for result in reversed(results)
            if result.get("type") == event_type and (seconds := _live_usage_seconds(result)) is not None
        ),
        None,
    )


_SESSION_TIME_BILLED_PROVIDERS: Final = frozenset({LlmProviders.XAI.value, LlmProviders.ZOOM_AI.value})


def _live_session_wall_clock_seconds(litellm_logging_obj: LitellmLoggingObject | None) -> float:
    if litellm_logging_obj is None:
        return 0.0
    model_call_details: Final = litellm_logging_obj.model_call_details
    start_time: Final = model_call_details.get("start_time")
    end_time: Final = model_call_details.get("end_time")
    if isinstance(start_time, datetime) and isinstance(end_time, datetime):
        return max((end_time - start_time).total_seconds(), 0.0)
    return 0.0


def _live_model_rate(
    model_name: str,
    custom_llm_provider: str,
    rate_field: Literal["input_cost_per_second", "input_cost_per_text_message", "input_cost_per_character"],
) -> float | None:
    model_info: Final = _lookup_model_info_or_none(model_name, custom_llm_provider)
    if model_info is None:
        return None
    rate: Final = model_info.get(rate_field)
    if isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(rate):
        return float(rate)
    return None


def _session_meter_cost(
    quantity: float,
    potential_model_names: Sequence[str | None],
    custom_llm_provider: str,
    rate_field: Literal["input_cost_per_second", "input_cost_per_text_message", "input_cost_per_character"],
    meter: Literal["voice", "audio", "text_messages", "characters"],
) -> float:
    """``quantity`` of one session meter at the first listed rate, from the Rust cost core where it prices it."""
    if not quantity:
        return 0.0
    whole: Final = int(quantity)
    nanos: Final = round((quantity - whole) * 1_000_000_000)
    timed: Final = rate_field == "input_cost_per_second"
    # a length the typed query cannot hold to the last bit is priced by the Python lookup
    exact: Final = whole + nanos / 1_000_000_000 == quantity if timed else whole == quantity
    rust_cost: Final = (
        rust_session_meter_cost(
            potential_model_names,
            custom_llm_provider,
            {meter: {"secs": whole, "nanos": nanos} if timed else whole},
        )
        if quantity > 0 and exact
        else None
    )
    if rust_cost is not None:
        return rust_cost
    return quantity * _first_live_model_rate(potential_model_names, custom_llm_provider, rate_field)


def _first_live_model_rate(
    potential_model_names: Sequence[str | None],
    custom_llm_provider: str,
    rate_field: Literal["input_cost_per_second", "input_cost_per_text_message", "input_cost_per_character"],
) -> float:
    return next(
        (
            rate
            for model_name in potential_model_names
            if model_name is not None
            and (rate := _live_model_rate(model_name, custom_llm_provider, rate_field)) is not None
        ),
        0.0,
    )


def _transcription_addon_pricing_models(litellm_logging_obj: LitellmLoggingObject | None) -> tuple[str, ...]:
    if litellm_logging_obj is None:
        return ()
    try:
        return _ADDON_PRICING_MODELS.validate_python(
            litellm_logging_obj.model_call_details.get(REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY, ())
        )
    except ValidationError:
        return ()


def _xai_metered_usage(litellm_logging_obj: LitellmLoggingObject | None) -> RealtimeMeteredUsage | None:
    if litellm_logging_obj is None:
        return None
    usage: Final = litellm_logging_obj.model_call_details.get(REALTIME_METERED_USAGE_KEY)
    return usage if isinstance(usage, RealtimeMeteredUsage) else None


def _zoom_ai_byol_llm(
    custom_llm_provider: str, litellm_logging_obj: LitellmLoggingObject | None
) -> tuple[str, str] | None:
    if custom_llm_provider != LlmProviders.ZOOM_AI.value or litellm_logging_obj is None:
        return None
    byol_llm: Final = litellm_logging_obj.model_call_details.get(ZOOM_AI_BYOL_LLM_KEY)
    if not isinstance(byol_llm, str):
        return None
    provider, _, model = byol_llm.partition("/")
    return provider, model


def _live_response_token_costs(
    response: _LiveResponsePayload,
    custom_llm_provider: str,
    data_residency: str | None,
) -> tuple[float, float]:
    if response.id is None or response.model is None or response.usage is None:
        return 0.0, 0.0
    try:
        usage: Final = get_usage_object(response.model_dump())
    except (ValidationError, TypeError, ValueError, KeyError, AttributeError):
        return 0.0, 0.0
    if usage is None:
        return 0.0, 0.0
    costs: Final = _candidate_realtime_token_costs(
        model_name=response.model,
        combined_usage_object=usage,
        custom_llm_provider=custom_llm_provider,
        data_residency=data_residency,
    )
    return (0.0, 0.0) if costs is None else costs


def live_delegated_model_costs(
    results: Sequence[Mapping[str, object]], custom_llm_provider: str, data_residency: str | None = None
) -> tuple[tuple[str, float], ...]:
    """Each model a GPT-Live session delegated a response to, with what that response cost."""
    return tuple(
        (response.model, cost)
        for response in _unique_live_response_payloads(results)
        if response.model is not None
        and (cost := sum(_live_response_token_costs(response, custom_llm_provider, data_residency))) > 0
    )


def _candidate_realtime_token_costs(
    model_name: str,
    combined_usage_object: Usage,
    custom_llm_provider: str,
    data_residency: str | None,
) -> tuple[float, float] | None:
    try:
        rust_costs: Final = rust_token_kind_cost(
            "tokens", model_name, custom_llm_provider, combined_usage_object, data_residency=data_residency
        )
        if rust_costs is not None:
            return rust_costs
        return generic_cost_per_token(
            model=model_name,
            usage=combined_usage_object,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
        )
    except Exception:
        return None


def _prices_tokens(entry: Mapping[str, object]) -> bool:
    return any(value is not None and "cost_per" in field and "token" in field for field, value in entry.items())


def _cost_map_entry_declares_pricing(
    model_name: str,
    custom_llm_provider: str,
    prices: Callable[[Mapping[str, object]], bool] = cost_map_entry_prices_anything,
) -> bool:
    """Whether the entry behind ``model_name`` sets any rate of its own, even a zero one.

    The name is resolved the way ``get_model_info`` resolves it before the raw entry is read,
    because a deployment-scoped name arrives here already carrying its provider prefix. Two raw
    lookups cannot strip that prefix, so a zero-rated override read as declaring nothing, and a
    session that should bill nothing fell through to the public rates instead.
    """
    resolved: Final = _cost_map_model_info(model_name, custom_llm_provider)
    entries: Final = (
        litellm.model_cost.get(resolved.get("key")) if resolved is not None else None,
        litellm.model_cost.get(model_name),
        litellm.model_cost.get(f"{custom_llm_provider}/{model_name}"),
    )
    return any(entry is not None and prices(entry) for entry in entries)


def _first_priced_realtime_token_costs(
    potential_model_names: Sequence[str | None],
    combined_usage_object: Usage,
    custom_llm_provider: str,
    data_residency: str | None,
) -> tuple[float, float]:
    candidate_costs: Final = (
        (model_name, costs)
        for model_name in potential_model_names
        if model_name is not None
        and (
            costs := _candidate_realtime_token_costs(
                model_name=model_name,
                combined_usage_object=combined_usage_object,
                custom_llm_provider=custom_llm_provider,
                data_residency=data_residency,
            )
        )
        is not None
    )
    return next(
        (
            costs
            for model_name, costs in candidate_costs
            if sum(costs) > 0 or _cost_map_entry_declares_pricing(model_name, custom_llm_provider)
        ),
        (0.0, 0.0),
    )


def handle_realtime_stream_cost_calculation(
    results: OpenAIRealtimeStreamList,
    combined_usage_object: Usage,
    custom_llm_provider: str,
    litellm_model_name: str,
    data_residency: str | None = None,
    litellm_logging_obj: LitellmLoggingObject | None = None,
    custom_pricing_model: str | None = None,
    base_pricing_model: str | None = None,
    deployment_models: Sequence[str | None] = (),
    token_model_info: ModelInfo | None = None,
) -> float:
    """
    Handles the cost calculation for realtime stream responses.

    Pick the 'response.done' events. Calculate total cost across all 'response.done' events.

    Args:
        results: A list of OpenAIRealtimeStreamBaseObject objects
        custom_pricing_model: deployment-scoped pricing key from the deployment's
            custom rates, tried ahead of the session-reported model
        base_pricing_model: the deployment's resolved base_model, tried ahead of the
            session-reported model but after custom rates
        token_model_info: the deployment's own prices, used for the token costs in place of a
            lookup when the deployment names a provider other than the call's
    """
    received_model: Final = next(
        (
            model_name
            for result in results
            if result["type"] in ("session.created", "session.started")
            and (model_name := _live_session_model(result)) is not None
        ),
        None,
    )
    potential_model_names: Final = (
        custom_pricing_model,
        base_pricing_model,
        received_model,
        litellm_model_name,
    )
    zoom_ai_byol_llm: Final = _zoom_ai_byol_llm(custom_llm_provider, litellm_logging_obj)
    input_cost_per_token, output_cost_per_token = (
        generic_cost_per_token(
            model=litellm_model_name,
            usage=combined_usage_object,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
            model_info=token_model_info,
        )
        if token_model_info is not None
        else _first_priced_realtime_token_costs(
            potential_model_names=(zoom_ai_byol_llm[1],),
            combined_usage_object=combined_usage_object,
            custom_llm_provider=zoom_ai_byol_llm[0],
            data_residency=None,
        )
        if zoom_ai_byol_llm is not None
        and not (
            custom_pricing_model is not None
            and _cost_map_entry_declares_pricing(custom_pricing_model, custom_llm_provider, _prices_tokens)
        )
        else _first_priced_realtime_token_costs(
            potential_model_names=potential_model_names,
            combined_usage_object=combined_usage_object,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
        )
    )
    transcription_cost: Final = (
        handle_realtime_transcription_cost_calculation(
            results=results,
            custom_llm_provider=custom_llm_provider,
            litellm_model_name=litellm_model_name,
            custom_pricing_model=custom_pricing_model,
            addon_pricing_models=_transcription_addon_pricing_models(litellm_logging_obj),
            deployment_model_info=token_model_info,
        )
        if custom_llm_provider != LlmProviders.ZOOM_AI.value
        and any(r.get("type") == _TRANSCRIPTION_COMPLETED_EVENT_TYPE for r in results)
        else 0.0
    )
    translation_cost: Final = handle_realtime_translation_cost_calculation(
        results=results,
        custom_llm_provider=custom_llm_provider,
        litellm_model_name=litellm_model_name,
        deployment_pricing_models=(custom_pricing_model, base_pricing_model, *deployment_models),
        session_model=received_model,
    )
    live_lifecycle_event_types: Final = frozenset({"session.started", "session.usage.updated", "session.closed"})
    live_session_started: Final = any(result["type"] == "session.started" for result in results)
    live_session_closed: Final = any(result["type"] == "session.closed" for result in results)
    live_event_seen: Final = any(result["type"] in live_lifecycle_event_types for result in results)
    closed_seconds: Final = _last_live_usage_seconds(results, "session.closed")
    reported_seconds: Final = _last_live_usage_seconds(results, "session.usage.updated")
    latest_reported_seconds: Final = 0.0 if reported_seconds is None else reported_seconds
    voice_seconds: Final = (
        closed_seconds
        if closed_seconds is not None
        else max(
            latest_reported_seconds,
            _live_session_wall_clock_seconds(litellm_logging_obj),
        )
        if live_session_started and not live_session_closed
        else latest_reported_seconds
    )
    live_model_names: Final = (
        (custom_pricing_model, base_pricing_model, received_model, litellm_model_name) if live_event_seen else ()
    )
    live_voice_cost: Final = _session_meter_cost(
        voice_seconds, live_model_names, custom_llm_provider, "input_cost_per_second", "voice"
    )
    xai_metered: Final = (
        _xai_metered_usage(litellm_logging_obj) if custom_llm_provider == LlmProviders.XAI.value else None
    )
    billed_audio_seconds: Final = (
        xai_metered.audio_seconds_sent + xai_metered.audio_seconds_received
        if xai_metered is not None and xai_metered.push_to_talk
        else _live_session_wall_clock_seconds(litellm_logging_obj)
        if custom_llm_provider in _SESSION_TIME_BILLED_PROVIDERS
        else 0.0
    )
    audio_duration_cost: Final = _session_meter_cost(
        billed_audio_seconds, potential_model_names, custom_llm_provider, "input_cost_per_second", "audio"
    )
    text_message_cost: Final = _session_meter_cost(
        xai_metered.text_messages if xai_metered is not None else 0,
        potential_model_names,
        custom_llm_provider,
        "input_cost_per_text_message",
        "text_messages",
    )
    characters: Final = (
        sum(map(realtime_speech_characters, results)) if custom_llm_provider == LlmProviders.ELEVENLABS.value else 0
    )
    character_rate: Final = token_model_info.get("input_cost_per_character") if token_model_info is not None else None
    speech_cost: Final = (
        characters * character_rate
        if characters and character_rate is not None
        else _session_meter_cost(
            characters, potential_model_names, custom_llm_provider, "input_cost_per_character", "characters"
        )
    )
    live_response_costs: Final = tuple(
        _live_response_token_costs(
            response=response,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
        )
        for response in _unique_live_response_payloads(results)
    )
    live_response_input_cost: Final = sum(costs[0] for costs in live_response_costs)
    live_response_output_cost: Final = sum(costs[1] for costs in live_response_costs)
    input_cost: Final = input_cost_per_token + live_response_input_cost
    output_cost: Final = output_cost_per_token + live_response_output_cost
    total_cost: Final = (
        input_cost
        + output_cost
        + transcription_cost
        + translation_cost
        + live_voice_cost
        + audio_duration_cost
        + text_message_cost
        + speech_cost
    )
    additional_costs: Final = tuple(
        (cost_name, cost)
        for cost_name, cost in (
            ("transcription_cost", transcription_cost),
            ("translation_cost", translation_cost),
            ("live_voice_cost", live_voice_cost),
            ("audio_duration_cost", audio_duration_cost),
            ("text_message_cost", text_message_cost),
            ("speech_cost", speech_cost),
        )
        if cost > 0
    )

    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=input_cost,
        completion_tokens_cost_usd_dollar=output_cost,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=total_cost,
        additional_costs=dict(additional_costs) if additional_costs else None,
        data_residency=data_residency,
    )

    return total_cost


def _translation_session_seconds(results: OpenAIRealtimeStreamList) -> tuple[float, float]:
    usage_events: Final = tuple(
        usage
        for result in results
        if (event := as_str_mapping(result)) is not None
        and event.get("type") == _TRANSLATION_CLOSED_EVENT_TYPE
        and (usage := as_str_mapping(event.get("usage"))) is not None
    )
    input_seconds: Final = sum(
        seconds
        for usage in usage_events
        if (seconds := normalized_audio_duration_seconds(usage.get("input_seconds"))) is not None
    )
    output_seconds: Final = sum(
        output_duration
        for usage in usage_events
        if (output_duration := normalized_audio_duration_seconds(usage.get("output_seconds"))) is not None
    )
    return float(input_seconds), float(output_seconds)


def _translation_per_second_rates(
    models: Sequence[str | None], custom_llm_provider: str
) -> tuple[float | None, float | None]:
    model_infos: Final = tuple(
        _lookup_model_info_or_none(model, custom_llm_provider) for model in models if model is not None
    )
    return (
        _first_declared_transcription_rate(("input_cost_per_second",), model_infos),
        _first_declared_transcription_rate(("output_cost_per_second",), model_infos),
    )


def handle_realtime_translation_cost_calculation(
    results: OpenAIRealtimeStreamList,
    custom_llm_provider: str,
    litellm_model_name: str,
    deployment_pricing_models: Sequence[str | None] = (),
    session_model: str | None = None,
) -> float:
    input_seconds, output_seconds = _translation_session_seconds(results)
    if input_seconds <= 0 and output_seconds <= 0:
        return 0.0
    models: Final = (*deployment_pricing_models, litellm_model_name, session_model)
    heard: Final = _exact_seconds(input_seconds)
    spoken: Final = _exact_seconds(output_seconds)
    rust_cost: Final = (
        None
        if heard is None or spoken is None
        else rust_session_meter_cost(models, custom_llm_provider, {"audio": heard, "translated": spoken})
    )
    if rust_cost is not None:
        return rust_cost
    input_rate, output_rate = _translation_per_second_rates(models, custom_llm_provider)
    return input_seconds * (input_rate or 0.0) + output_seconds * (output_rate or 0.0)


def _exact_seconds(seconds: float) -> Mapping[str, int] | None:
    """``seconds`` as the typed query holds a length. None where it cannot hold it to the last bit."""
    if not math.isfinite(seconds) or seconds < 0:
        return None
    whole: Final = int(seconds)
    nanos: Final = round((seconds - whole) * 1_000_000_000)
    return {"secs": whole, "nanos": nanos} if whole + nanos / 1_000_000_000 == seconds else None


def _exact_count(value: object) -> int | None:
    """A token count the typed query can hold. None for a missing, fractional or negative one."""
    count: Final = normalized_audio_duration_seconds(value) or 0.0
    return int(count) if count >= 0 and int(count) == count else None


def _rust_clip_facts(usage: Mapping[str, object]) -> Mapping[str, object] | None:
    """What a transcribed clip bills, as the session query reads it. None leaves the clip to the Python rule."""
    match usage.get("type"):
        case "duration":
            seconds: Final = _exact_seconds(float(normalized_audio_duration_seconds(usage.get("seconds")) or 0.0))
            return None if seconds is None else {"audio": seconds}
        case "tokens":
            details: Final = as_str_mapping(usage.get("input_token_details")) or {}
            audio: Final = _exact_count(details.get("audio_tokens"))
            text: Final = _exact_count(details.get("text_tokens"))
            output: Final = _exact_count(usage.get("output_tokens"))
            if audio is None or text is None or output is None:
                return None
            return {"transcribed": {"audio": audio, "text": text, "output": output}}
        case _:
            return None


_CLIP_RATE_KEYS: Final = (
    "input_cost_per_second",
    "input_cost_per_audio_token",
    "input_cost_per_token",
    "output_cost_per_token",
)


def _prices_as_its_cost_map_row(info: ModelInfo | None, custom_llm_provider: str) -> bool:
    """Whether ``info`` bills a clip at the rates of the cost map row it names, which is the row Rust reads for
    the call's provider. A deployment's own rates laid over that row, or a row of another provider, are not."""
    if info is None:
        return True
    declared: Final = cast("Mapping[str, object] | None", litellm.model_cost.get(info["key"]))  # pyright: ignore[reportUnknownMemberType]  # the cost map is an untyped dict
    return (
        declared is not None
        and declared.get("litellm_provider") == custom_llm_provider
        and all(declared.get(key) is None or info.get(key) == declared.get(key) for key in _CLIP_RATE_KEYS)
    )


def _clip_cost(
    usage: Mapping[str, object],
    model_info: ModelInfo | None,
    custom_llm_provider: str,
    override_info: ModelInfo | None = None,
) -> float:
    """One transcribed clip at the first of the override and the model row that declares each price, from the
    Rust cost core where it prices the clip."""
    facts: Final = _rust_clip_facts(usage)
    rust_cost: Final = (
        None
        if facts is None or not _prices_as_its_cost_map_row(override_info, custom_llm_provider)
        else rust_session_meter_cost(
            [info["key"] for info in (override_info, model_info) if info is not None], custom_llm_provider, facts
        )
    )
    if rust_cost is not None:
        return rust_cost
    return _transcription_usage_cost(dict(usage), model_info, override_info)


def handle_realtime_transcription_cost_calculation(
    results: OpenAIRealtimeStreamList,
    custom_llm_provider: str,
    litellm_model_name: str,
    custom_pricing_model: str | None = None,
    addon_pricing_models: Sequence[str] = (),
    deployment_model_info: ModelInfo | None = None,
) -> float:
    """
    Cost for realtime transcription sessions (e.g. gpt-realtime-whisper).

    Transcription sessions emit no `response.done` events; instead each
    `conversation.item.input_audio_transcription.completed` event carries a
    `usage` object billed by the ASR model. The usage is one of:
      - {"type": "duration", "seconds": <float>}  → priced via input_cost_per_second
      - {"type": "tokens", "input_tokens": ...}    → priced via input/audio token cost
    """
    configured_models: Final = tuple(accumulate(map(_session_transcription_model, results), _newer_model))
    clips: Final = tuple(
        (as_str_mapping(result.get("usage")) or {}, configured)
        for result, configured in zip(results, configured_models, strict=True)
        if result.get("type") == _TRANSCRIPTION_COMPLETED_EVENT_TYPE
    )
    if not clips:
        return 0.0

    fallback_model: Final = _get_transcription_model_name_from_results(results) or litellm_model_name
    clip_models: Final = tuple((usage, configured or fallback_model) for usage, configured in clips)
    model_infos: Final = MappingProxyType(
        {model: _cost_map_model_info(model, custom_llm_provider) for model in frozenset(m for _, m in clip_models)}
    )
    override_info: Final = (
        deployment_model_info
        if deployment_model_info is not None
        else _cost_map_model_info(custom_pricing_model, custom_llm_provider)
        if custom_pricing_model is not None
        else None
    )
    base_cost: Final = sum(
        (_clip_cost(usage, model_infos[model], custom_llm_provider, override_info) for usage, model in clip_models),
        0.0,
    )
    addon_cost: Final = sum(
        (
            _clips_cost(clips, _cost_map_model_info(addon, custom_llm_provider), custom_llm_provider)
            for addon in addon_pricing_models
        ),
        0.0,
    )
    return base_cost + addon_cost


def _clips_cost(
    clips: Sequence[tuple[Mapping[str, object], str | None]], model_info: ModelInfo | None, custom_llm_provider: str
) -> float:
    return sum((_clip_cost(usage, model_info, custom_llm_provider) for usage, _ in clips), 0.0)


_TRANSCRIPTION_SESSION_EVENT_TYPES: Final = frozenset(
    {"transcription_session.created", "transcription_session.updated", "session.created", "session.updated"}
)


def _str_field(mapping: Mapping[str, object] | None, key: str) -> str | None:
    value: Final = None if mapping is None else mapping.get(key)
    return value if isinstance(value, str) and value else None


def _configured_transcription_model(session: Mapping[str, object]) -> str | None:
    audio_input: Final = as_str_mapping((as_str_mapping(session.get("audio")) or {}).get("input"))
    nested: Final = _str_field(as_str_mapping((audio_input or {}).get("transcription")), "model")
    return nested or _str_field(as_str_mapping(session.get("input_audio_transcription")), "model")


def _session_of(result: Mapping[str, object]) -> Mapping[str, object] | None:
    return as_str_mapping(result.get("session")) if result.get("type") in _TRANSCRIPTION_SESSION_EVENT_TYPES else None


def _session_transcription_model(result: Mapping[str, object]) -> str | None:
    session: Final = _session_of(result)
    return None if session is None else _configured_transcription_model(session)


def _newer_model(current: str | None, newer: str | None) -> str | None:
    return newer or current


def _get_transcription_model_name_from_results(
    results: OpenAIRealtimeStreamList,
) -> str | None:
    return next(
        (model for result in results if (model := _str_field(_session_of(result), "model"))),
        None,
    )
