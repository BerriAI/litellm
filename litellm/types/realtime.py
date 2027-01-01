from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

from pydantic import ConfigDict, Field
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.types.llms.base import LiteLLMBaseModel

from .llms.openai import (
    OpenAIRealtimeEvents,
    OpenAIRealtimeOutputItemDone,
    OpenAIRealtimeResponseDelta,
)

ALL_DELTA_TYPES = Literal["text", "audio"]


LIVE_SESSION_ID_HEADER: Final = "x-litellm-live-session-id"


class RealtimeResponseTransformInput(TypedDict):
    session_configuration_request: str | None
    current_output_item_id: (
        str | None
    )  # used to check if this is a new content.delta or a continuation of a previous content.delta
    current_response_id: (
        str | None
    )  # used to check if this is a new content.delta or a continuation of a previous content.delta
    current_delta_chunks: list[OpenAIRealtimeResponseDelta] | None
    current_item_chunks: list[OpenAIRealtimeOutputItemDone] | None
    current_conversation_id: str | None
    current_delta_type: ALL_DELTA_TYPES | None


class RealtimeResponseTypedDict(TypedDict):
    terminal_error: NotRequired[ReadOnly[bool]]
    response: OpenAIRealtimeEvents | list[OpenAIRealtimeEvents]
    current_output_item_id: str | None
    current_response_id: str | None
    current_delta_chunks: list[OpenAIRealtimeResponseDelta] | None
    current_conversation_id: str | None
    current_item_chunks: list[OpenAIRealtimeOutputItemDone] | None
    current_delta_type: ALL_DELTA_TYPES | None
    session_configuration_request: str | None


class RealtimeModalityResponseTransformOutput(TypedDict):
    returned_message: list[OpenAIRealtimeEvents]
    current_output_item_id: str | None
    current_response_id: str | None
    current_conversation_id: str | None
    current_delta_chunks: list[OpenAIRealtimeResponseDelta] | None
    current_delta_type: ALL_DELTA_TYPES | None


class RealtimeQueryParams(TypedDict, total=False):
    model: str
    intent: str | None
    call_id: ReadOnly[str]


# ---------------------------------------------------------------------------
# WebRTC / client_secrets types  (POST /v1/realtime/client_secrets)
# ---------------------------------------------------------------------------


class RealtimeExpiresAfter(LiteLLMBaseModel):
    """Expiration config for a client secret."""

    anchor: str | None = "created_at"
    seconds: int | None = None


class RealtimeAudioTranscriptionConfig(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    model: str | None = None
    delay: str | None = None
    keywords: Sequence[str] | None = None
    language: str | None = None
    languages: Sequence[str] | None = None
    prompt: str | None = None


class RealtimeAudioInputConfig(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    format: str | Mapping[str, object] | None = None
    noise_reduction: Mapping[str, object] | None = None
    transcription: RealtimeAudioTranscriptionConfig | None = None
    turn_detection: Mapping[str, object] | None = None


class RealtimeAudioOutputConfig(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    format: str | Mapping[str, object] | None = None
    language: str | None = None
    voice: str | Mapping[str, object] | None = None


class RealtimeSessionAudioConfig(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    input: RealtimeAudioInputConfig | None = None
    output: RealtimeAudioOutputConfig | None = None


class RealtimeSessionConfig(LiteLLMBaseModel):
    """
    Session configuration nested inside the client_secrets request body.

    Mirrors OpenAI's RealtimeSessionCreateRequest (type=realtime) and
    RealtimeTranscriptionSessionCreateRequest (type=transcription).
    Extra/unknown fields are passed through unchanged.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    type: str | None = None
    model: str | None = None
    instructions: str | None = None
    audio: RealtimeSessionAudioConfig | None = None
    include: list[str] | None = None
    max_output_tokens: int | str | None = None
    output_modalities: list[str] | None = None
    tool_choice: object | None = None
    tools: list[dict[str, object]] | None = None
    tracing: object | None = None
    truncation: object | None = None
    prompt: dict[str, object] | None = None


class RealtimeClientSecretRequest(LiteLLMBaseModel):
    """
    Request body for POST /v1/realtime/client_secrets.

    LiteLLM also accepts a top-level `model` field for routing when
    session.model is absent (LiteLLM extension, not forwarded to OpenAI).
    """

    expires_after: RealtimeExpiresAfter | None = None
    session: RealtimeSessionConfig | None = None
    # LiteLLM-only routing hint — stripped before forwarding upstream
    model: str | None = None


class RealtimeClientSecretResponse(LiteLLMBaseModel):
    """
    Response from POST /v1/realtime/client_secrets.

    Both the top-level `value` and `session.client_secret.value`
    will contain the encrypted token instead of the raw ephemeral key.
    The `session` field is kept as a raw dict so unknown fields pass through.
    """

    expires_at: int | None = None
    value: str
    session: dict[str, object] | None = None


class LiveAcceptedSession(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    type: Literal["live"]
    model: str


class LiveSessionAcceptRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    session: LiveAcceptedSession


class LiveSessionRejectRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    status_code: int = Field(ge=300, le=699)


class LiveSessionReferRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    target_uri: str


class LiveForkTransport(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["webrtc"]
    sdp: str


class LiveSessionForkRequest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    transport: LiveForkTransport
    session: Mapping[str, object] | None = None


class LiveForkedSession(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class LiveSessionForkResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    session: LiveForkedSession
    transport: LiveForkTransport


class RealtimeTranscriptionSessionRequest(LiteLLMBaseModel):
    """
    Request body for POST /v1/realtime/transcription_sessions.

    Mirrors OpenAI's RealtimeTranscriptionSessionCreateRequest. The model used
    for routing is taken from the LiteLLM-only top-level `model` hint, falling
    back to `input_audio_transcription.model`. All other fields pass through
    unchanged to the provider.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    # LiteLLM-only routing hint — stripped before forwarding upstream.
    model: str | None = None
    input_audio_transcription: dict[str, Any] | None = None
    audio: RealtimeSessionAudioConfig | None = None

    def resolved_model(self) -> str | None:
        if self.model:
            return self.model
        if self.input_audio_transcription:
            return self.input_audio_transcription.get("model")
        if self.audio and self.audio.input and self.audio.input.transcription:
            return self.audio.input.transcription.model
        return None


class RealtimeTranscriptionSessionResponse(LiteLLMBaseModel):
    """
    Response from POST /v1/realtime/transcription_sessions.

    `client_secret.value` contains the encrypted token instead of the raw
    ephemeral key. Unknown fields pass through unchanged.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    client_secret: dict[str, object] | None = None


class RealtimeErrorDetail(TypedDict):
    type: ReadOnly[str]
    message: ReadOnly[str]


class RealtimeErrorEvent(TypedDict):
    type: ReadOnly[Literal["error"]]
    error: ReadOnly[RealtimeErrorDetail]


class RealtimeInputAudioTranscriptionUsageInputTokenDetails(TypedDict):
    text_tokens: ReadOnly[int]
    audio_tokens: ReadOnly[int]


class RealtimeInputAudioTranscriptionTokenUsage(TypedDict):
    type: ReadOnly[Literal["tokens"]]
    input_tokens: ReadOnly[int]
    output_tokens: ReadOnly[int]
    total_tokens: ReadOnly[int]
    input_token_details: ReadOnly[RealtimeInputAudioTranscriptionUsageInputTokenDetails]


class RealtimeInputAudioTranscriptionDurationUsage(TypedDict):
    type: ReadOnly[Literal["duration"]]
    seconds: ReadOnly[float]
    input_text_tokens: NotRequired[ReadOnly[int]]


RealtimeInputAudioTranscriptionUsage = (
    RealtimeInputAudioTranscriptionTokenUsage | RealtimeInputAudioTranscriptionDurationUsage
)
