from typing import Literal

from pydantic import ConfigDict
from typing_extensions import ReadOnly, TypedDict

from litellm.types.llms.base import LiteLLMBaseModel


class VertexGeminiTranscriptionInlineData(TypedDict):
    mimeType: ReadOnly[str]
    data: ReadOnly[str]


class VertexGeminiTranscriptionPart(TypedDict):
    inlineData: ReadOnly[VertexGeminiTranscriptionInlineData]


class VertexGeminiTranscriptionContent(TypedDict):
    role: ReadOnly[Literal["user"]]
    parts: ReadOnly[tuple[VertexGeminiTranscriptionPart, ...]]


class VertexGeminiTranscriptionAudioConfig(TypedDict, total=False):
    languageCodes: ReadOnly[tuple[str, ...]]
    customVocabulary: ReadOnly[tuple[str, ...]]
    wordTimestamp: ReadOnly[bool]
    diarization: ReadOnly[bool]


class VertexGeminiTranscriptionGenerationConfig(TypedDict):
    audioTranscriptionConfig: ReadOnly[VertexGeminiTranscriptionAudioConfig]


class VertexGeminiTranscriptionRequest(TypedDict):
    contents: ReadOnly[tuple[VertexGeminiTranscriptionContent, ...]]
    generationConfig: ReadOnly[VertexGeminiTranscriptionGenerationConfig]


class VertexGeminiTranscriptionWord(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    word: str | None = None
    startOffset: str | None = None
    endOffset: str | None = None


class VertexGeminiAudioTranscription(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    speakerLabel: str | None = None
    words: tuple[VertexGeminiTranscriptionWord, ...] = ()


class VertexGeminiTranscriptionResponsePart(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str | None = None
    audioTranscription: VertexGeminiAudioTranscription | None = None


class VertexGeminiTranscriptionResponseContent(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    parts: tuple[VertexGeminiTranscriptionResponsePart, ...] = ()


class VertexGeminiTranscriptionCandidate(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    content: VertexGeminiTranscriptionResponseContent | None = None


class VertexGeminiTranscriptionModalityTokens(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    modality: str | None = None
    tokenCount: int = 0


class VertexGeminiTranscriptionUsageMetadata(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore")

    promptTokenCount: int = 0
    candidatesTokenCount: int = 0
    totalTokenCount: int = 0
    promptTokensDetails: tuple[VertexGeminiTranscriptionModalityTokens, ...] = ()


class VertexGeminiTranscriptionResponse(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    candidates: tuple[VertexGeminiTranscriptionCandidate, ...] = ()
    usageMetadata: VertexGeminiTranscriptionUsageMetadata | None = None
