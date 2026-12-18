import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final
from urllib.parse import urlparse

import httpx

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    AZURE_SPEECH_BATCH_MODEL,
    AZURE_SPEECH_BATCH_PATH_PREFIX,
    AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
    AZURE_SPEECH_FAST_TRANSCRIPTION_MODEL,
    AZURE_SPEECH_FAST_TRANSCRIPTION_PATH,
    AZURE_SPEECH_MILLISECONDS_PER_SECOND,
    AZURE_SPEECH_PRICING_MODEL,
    AZURE_SPEECH_SHORT_AUDIO_MODEL,
    AZURE_SPEECH_SHORT_AUDIO_PATH_PREFIX,
    AZURE_SPEECH_TICKS_PER_SECOND,
)
from litellm.cost.transcription.calculator import transcription_cost
from litellm.litellm_core_utils.audio_utils.utils import calculate_request_duration
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import (
    get_standard_logging_object_payload,
)
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.types.utils import StandardPassThroughResponseObject


class AzureSpeechPassthroughLoggingHandler:
    @staticmethod
    def _is_short_audio_route(url_route: str) -> bool:
        path: Final = urlparse(url_route).path
        return path.rfind(AZURE_SPEECH_SHORT_AUDIO_PATH_PREFIX) > path.rfind(AZURE_SPEECH_BATCH_PATH_PREFIX)

    @staticmethod
    def _is_fast_transcription_route(url_route: str) -> bool:
        return urlparse(url_route).path.endswith(AZURE_SPEECH_FAST_TRANSCRIPTION_PATH)

    @staticmethod
    def _model_from_url_route(url_route: str) -> str:
        if AzureSpeechPassthroughLoggingHandler._is_short_audio_route(url_route):
            return f"{AZURE_SPEECH_CUSTOM_LLM_PROVIDER}/{AZURE_SPEECH_SHORT_AUDIO_MODEL}"
        if AzureSpeechPassthroughLoggingHandler._is_fast_transcription_route(url_route):
            return f"{AZURE_SPEECH_CUSTOM_LLM_PROVIDER}/{AZURE_SPEECH_FAST_TRANSCRIPTION_MODEL}"
        return f"{AZURE_SPEECH_CUSTOM_LLM_PROVIDER}/{AZURE_SPEECH_BATCH_MODEL}"

    @staticmethod
    def _definition_from_multipart_body(httpx_response: httpx.Response) -> str | None:
        content_type: Final = httpx_response.request.headers.get("content-type", "")
        boundary_match: Final = re.search(r"boundary=(?P<boundary>[^;]+)", content_type)
        if boundary_match is None:
            return None
        boundary: Final = boundary_match.group("boundary").strip().strip('"')
        try:
            request_content: Final = httpx_response.request.content
        except RuntimeError:
            return None
        definition_pattern: Final = re.compile(
            rb'Content-Disposition: form-data; name="definition"\r\n\r\n(?P<definition>.*?)\r\n--'
            + re.escape(boundary.encode()),
            re.DOTALL,
        )
        definition_match: Final = definition_pattern.search(request_content)
        if definition_match is None:
            return None
        return definition_match.group("definition").decode("utf-8", errors="ignore")

    @staticmethod
    def _enhanced_mode_model(request_body: Mapping[str, object], httpx_response: httpx.Response) -> str | None:
        definition: object = request_body.get("definition")
        if definition is None:
            definition = AzureSpeechPassthroughLoggingHandler._definition_from_multipart_body(httpx_response)
        if isinstance(definition, str):
            try:
                definition = json.loads(definition)
            except json.JSONDecodeError:
                return None
        if not isinstance(definition, Mapping):
            return None
        enhanced_mode: Final = definition.get("enhancedMode")
        if not isinstance(enhanced_mode, Mapping) or enhanced_mode.get("enabled") is not True:
            return None
        model: Final = enhanced_mode.get("model")
        return model if isinstance(model, str) and model else None

    @staticmethod
    def _recognized_audio_seconds(response_body: Mapping[str, object] | Sequence[object] | None) -> float:
        if not isinstance(response_body, Mapping):
            return 0.0
        offset: Final = response_body.get("Offset")
        duration: Final = response_body.get("Duration")
        if not isinstance(offset, int) or not isinstance(duration, int):
            return 0.0
        return (offset + duration) / AZURE_SPEECH_TICKS_PER_SECOND

    @staticmethod
    def _uploaded_audio_seconds(httpx_response: httpx.Response) -> float:
        try:
            uploaded_audio: Final = httpx_response.request.content
        except RuntimeError:
            return 0.0
        return calculate_request_duration(uploaded_audio) or 0.0

    @staticmethod
    def _short_audio_seconds(
        httpx_response: httpx.Response, response_body: Mapping[str, object] | Sequence[object] | None
    ) -> float:
        return max(
            AzureSpeechPassthroughLoggingHandler._uploaded_audio_seconds(httpx_response),
            AzureSpeechPassthroughLoggingHandler._recognized_audio_seconds(response_body),
        )

    @staticmethod
    def _fast_transcription_audio_seconds(response_body: Mapping[str, object] | Sequence[object] | None) -> float:
        if not isinstance(response_body, Mapping):
            return 0.0
        duration_milliseconds: Final = response_body.get("durationMilliseconds")
        if not isinstance(duration_milliseconds, int):
            return 0.0
        return duration_milliseconds / AZURE_SPEECH_MILLISECONDS_PER_SECOND

    @staticmethod
    def _billed_audio_seconds(
        url_route: str,
        httpx_response: httpx.Response,
        response_body: Mapping[str, object] | Sequence[object] | None,
    ) -> float:
        if AzureSpeechPassthroughLoggingHandler._is_short_audio_route(url_route):
            return AzureSpeechPassthroughLoggingHandler._short_audio_seconds(httpx_response, response_body)
        if AzureSpeechPassthroughLoggingHandler._is_fast_transcription_route(url_route):
            return AzureSpeechPassthroughLoggingHandler._fast_transcription_audio_seconds(response_body)
        return 0.0

    @staticmethod
    def _price_with_model(pricing_model: str, audio_seconds: float) -> float:
        prompt_cost, completion_cost = transcription_cost(
            model=pricing_model,
            custom_llm_provider="azure",
            duration=audio_seconds,
        )
        return prompt_cost + completion_cost

    @staticmethod
    def _response_cost(
        url_route: str,
        httpx_response: httpx.Response,
        response_body: Mapping[str, object] | Sequence[object] | None,
        enhanced_mode_model: str | None = None,
    ) -> float:
        audio_seconds: Final = AzureSpeechPassthroughLoggingHandler._billed_audio_seconds(
            url_route, httpx_response, response_body
        )
        if audio_seconds <= 0.0:
            return 0.0
        pricing_model: Final = (
            f"azure/speech/{enhanced_mode_model}" if enhanced_mode_model else AZURE_SPEECH_PRICING_MODEL
        )
        try:
            return AzureSpeechPassthroughLoggingHandler._price_with_model(pricing_model, audio_seconds)
        except Exception as e:  # noqa: BLE001  # a missing price entry must not drop the spend log row
            if pricing_model == AZURE_SPEECH_PRICING_MODEL:
                verbose_proxy_logger.warning(
                    "No price for %s, logging Azure Speech call at zero cost: %s", AZURE_SPEECH_PRICING_MODEL, e
                )
                return 0.0
            verbose_proxy_logger.warning(
                "No price for %s, falling back to %s: %s", pricing_model, AZURE_SPEECH_PRICING_MODEL, e
            )
        try:
            return AzureSpeechPassthroughLoggingHandler._price_with_model(AZURE_SPEECH_PRICING_MODEL, audio_seconds)
        except Exception as e:  # noqa: BLE001  # a missing price entry must not drop the spend log row
            verbose_proxy_logger.warning(
                "No price for %s, logging Azure Speech call at zero cost: %s", AZURE_SPEECH_PRICING_MODEL, e
            )
            return 0.0

    @staticmethod
    def azure_speech_passthrough_handler(
        httpx_response: httpx.Response,
        response_body: Mapping[str, object] | Sequence[object] | None,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: Mapping[str, object],
        **kwargs: object,  # kwargs-ok: the passthrough logging dispatch forwards shared logging kwargs to every handler
    ) -> PassThroughEndpointLoggingTypedDict:
        try:
            enhanced_mode_model: Final = (
                AzureSpeechPassthroughLoggingHandler._enhanced_mode_model(request_body, httpx_response)
                if AzureSpeechPassthroughLoggingHandler._is_fast_transcription_route(url_route)
                else None
            )
            model_name: Final = (
                f"{AZURE_SPEECH_CUSTOM_LLM_PROVIDER}/{enhanced_mode_model}"
                if enhanced_mode_model
                else AzureSpeechPassthroughLoggingHandler._model_from_url_route(url_route)
            )
            response_cost: Final = AzureSpeechPassthroughLoggingHandler._response_cost(
                url_route, httpx_response, response_body, enhanced_mode_model
            )

            updated_kwargs: Final = {
                **kwargs,
                "model": model_name,
                "custom_llm_provider": AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
                "response_cost": response_cost,
            }
            logging_obj.model_call_details.update(
                model=model_name,
                custom_llm_provider=AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
                response_cost=response_cost,
            )

            standard_logging_object: Final = get_standard_logging_object_payload(
                kwargs=updated_kwargs,
                init_response_obj=StandardPassThroughResponseObject(response=result),
                start_time=start_time,
                end_time=end_time,
                logging_obj=logging_obj,
                status="success",
            )

            handler_payload: Final[PassThroughEndpointLoggingTypedDict] = {
                "result": StandardPassThroughResponseObject(response=result),
                "kwargs": {**updated_kwargs, "standard_logging_object": standard_logging_object},
            }
        except Exception as e:  # noqa: BLE001  # logging must never fail the forwarded request
            verbose_proxy_logger.exception("Error in Azure Speech passthrough logging handler: %s", e)
            fallback_payload: Final[PassThroughEndpointLoggingTypedDict] = {
                "result": StandardPassThroughResponseObject(response=result),
                "kwargs": kwargs,
            }
            return fallback_payload
        return handler_payload
