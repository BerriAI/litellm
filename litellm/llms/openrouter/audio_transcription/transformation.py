from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.audio_utils.utils import (
    normalized_audio_duration_seconds,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, finite_cost
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
)
from litellm.llms.openai.transcriptions.whisper_transformation import (
    OpenAIWhisperAudioTranscriptionConfig,
)
from litellm.types.utils import (
    FileTypes,
    TranscriptionResponse,
    TranscriptionUsageDurationObject,
)


class OpenRouterAudioTranscriptionConfig(OpenAIWhisperAudioTranscriptionConfig):
    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        return AudioTranscriptionRequestData(
            data={"model": model, "file": audio_file, **optional_params},
        )


def normalize_openrouter_transcription_response(
    response: TranscriptionResponse,
    raw_response: Mapping[str, object],
) -> TranscriptionResponse:
    usage: Final = as_str_mapping(raw_response.get("usage"))
    if usage is None:
        return response

    reported_seconds: Final = normalized_audio_duration_seconds(usage.get("seconds"))

    normalized_usage: Final = (
        TranscriptionUsageDurationObject(
            type="duration",
            seconds=reported_seconds,
        )
        if response.usage is None and usage.get("type") is None and reported_seconds is not None
        else response.usage
    )

    normalized_response: Final = response.model_copy(update={"usage": normalized_usage})

    raw_cost: Final = usage.get("cost")
    reported_cost: Final = (
        finite_cost(float(raw_cost)) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) else None
    )

    additional_headers: Final = as_str_mapping(response.hidden_params.get("additional_headers"))

    normalized_response.hidden_params = {
        **response.hidden_params,
        **(
            {
                "additional_headers": {
                    **(additional_headers or {}),
                    "llm_provider-x-litellm-response-cost": reported_cost,
                }
            }
            if reported_cost is not None and reported_cost >= 0
            else {}
        ),
    }

    return normalized_response
