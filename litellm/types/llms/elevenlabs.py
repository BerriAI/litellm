from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal, TypeAlias

from pydantic import ConfigDict, Field, JsonValue, StrictBool, StrictStr
from typing_extensions import ReadOnly, TypedDict

from litellm.types.llms.base_model import LiteLLMBaseModel

ElevenLabsCommitStrategy: TypeAlias = Literal["vad", "manual", "turn_prediction"]
ElevenLabsEntityFilter: TypeAlias = StrictStr | tuple[StrictStr, ...]
ElevenLabsEntityRedactionMode: TypeAlias = Literal["entity_type", "enumerated_entity_type", "redacted"]
ElevenLabsErrorType: TypeAlias = Literal[
    "error",
    "auth_error",
    "quota_exceeded",
    "commit_throttled",
    "unaccepted_terms",
    "rate_limited",
    "queue_overflow",
    "resource_exhausted",
    "session_time_limit_exceeded",
    "input_error",
    "invalid_request",
    "chunk_size_exceeded",
    "insufficient_audio_activity",
    "transcriber_error",
]


class ElevenLabsRealtimeOptions(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    commit_strategy: ElevenLabsCommitStrategy | None = None
    end_of_turn_threshold: float | None = Field(default=None, ge=0.7, le=0.95, allow_inf_nan=False)
    eager_end_of_turn_threshold: float | None = Field(default=None, ge=0.3, le=0.95, allow_inf_nan=False)
    keyterms: tuple[StrictStr, ...] | None = None
    secondary_languages: tuple[StrictStr, ...] | None = None
    num_channels: int | None = Field(default=None, ge=1)
    use_multi_channel: StrictBool | None = None
    no_verbatim: StrictBool | None = None
    multilang_mode: StrictBool | None = None
    include_timestamps: StrictBool | None = None
    include_language_detection: StrictBool | None = None
    diarize: StrictBool | None = None
    infer_speaker_names: StrictBool | None = None
    entity_detection: ElevenLabsEntityFilter | None = None
    entity_redaction: ElevenLabsEntityFilter | None = None
    entity_redaction_mode: ElevenLabsEntityRedactionMode | None = None
    transcript_edit: StrictStr | None = Field(default=None, max_length=2000)
    filter_background_audio: StrictBool | None = None
    vad_threshold: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vad_silence_threshold_secs: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    min_speech_duration_ms: int | None = Field(default=None, ge=0)
    min_silence_duration_ms: int | None = Field(default=None, ge=0)
    keepalive_interval_ms: int | None = Field(default=None, ge=500, le=10_000)
    enable_logging: StrictBool | None = None
    include_unstable_partials: StrictBool | None = None


class ElevenLabsRealtimeConfigure(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["configure"] = "configure"
    query: str
    sample_rate: int
    channels: int = 1


class ElevenLabsInputAudioChunk(TypedDict):
    message_type: ReadOnly[Literal["input_audio_chunk"]]
    audio_base_64: ReadOnly[str]
    commit: ReadOnly[bool]
    sample_rate: ReadOnly[int]


class ElevenLabsSessionStarted(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    message_type: Literal["session_started"]
    session_id: str


class ElevenLabsPartialTranscript(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    message_type: Literal["partial_transcript"]
    text: str


class ElevenLabsCommittedTranscript(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    message_type: Literal["committed_transcript"]
    text: str


class ElevenLabsWarning(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    message_type: Literal["warning"]
    warning: str


class ElevenLabsErrorMessage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    message_type: ElevenLabsErrorType
    error: str


@dataclass(frozen=True, slots=True)
class ElevenLabsProviderEvent:
    message_type: str
    data: Mapping[str, JsonValue]


ElevenLabsServerMessageUnion: TypeAlias = (
    ElevenLabsSessionStarted
    | ElevenLabsPartialTranscript
    | ElevenLabsCommittedTranscript
    | ElevenLabsWarning
    | ElevenLabsErrorMessage
)
ElevenLabsServerMessage: TypeAlias = Annotated[ElevenLabsServerMessageUnion, Field(discriminator="message_type")]
ElevenLabsParsedServerMessage: TypeAlias = ElevenLabsServerMessageUnion | ElevenLabsProviderEvent
