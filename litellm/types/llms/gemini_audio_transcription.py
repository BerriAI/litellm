from typing import Literal

from pydantic import ConfigDict
from typing_extensions import ReadOnly, Required, TypedDict

from litellm.types.llms.base import LiteLLMBaseModel


class GeminiTranscriptionAudioInput(TypedDict):
    type: ReadOnly[Literal["audio"]]
    data: ReadOnly[str]
    mime_type: ReadOnly[str]


class GeminiTranscriptionVerbatimMode(TypedDict, total=False):
    type: ReadOnly[Required[Literal["verbatim"]]]
    timestamp_granularities: ReadOnly[tuple[Literal["word"], ...]]
    diarization_mode: ReadOnly[Literal["speaker"]]


class GeminiTranscriptionConfig(TypedDict, total=False):
    language_codes: ReadOnly[tuple[str, ...]]
    mode: ReadOnly[GeminiTranscriptionVerbatimMode]


class GeminiTranscriptionGenerationConfig(TypedDict):
    transcription_config: ReadOnly[GeminiTranscriptionConfig]


class GeminiTranscriptionInteractionRequest(TypedDict, total=False):
    model: ReadOnly[Required[str]]
    input: ReadOnly[Required[tuple[GeminiTranscriptionAudioInput, ...]]]
    generation_config: ReadOnly[GeminiTranscriptionGenerationConfig]


class GeminiTranscriptionWordAnnotation(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    text: str | None = None
    speaker: str | None = None
    start_offset: str | None = None
    end_offset: str | None = None


class GeminiTranscriptionContent(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    text: str | None = None
    annotations: tuple[GeminiTranscriptionWordAnnotation, ...] = ()


class GeminiTranscriptionStep(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    content: tuple[GeminiTranscriptionContent, ...] = ()


class GeminiTranscriptionModalityTokens(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    modality: str | None = None
    tokens: int = 0


class GeminiTranscriptionUsage(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    total_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    input_tokens_by_modality: tuple[GeminiTranscriptionModalityTokens, ...] = ()


class GeminiTranscriptionError(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    code: int | str | None = None
    status: str | None = None
    message: str | None = None


class GeminiTranscriptionInteractionResponse(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    id: str | None = None
    status: str | None = None
    error: GeminiTranscriptionError | None = None
    usage: GeminiTranscriptionUsage | None = None
    steps: tuple[GeminiTranscriptionStep, ...] = ()
