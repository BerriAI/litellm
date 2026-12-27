import base64
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import set_response_cost_in_hidden_params
from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.llms.opencode.common_utils import (
    OPENCODE_PROVIDER,
    OpenCodeError,
    opencode_api_base,
    opencode_api_key,
    opencode_model_info,
    opencode_reported_cost,
)
from litellm.types.utils import CompletionTokensDetailsWrapper, Usage

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent

_STRING_HEADERS: Final = TypeAdapter(dict[str, str])
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_SSE_MEDIA_TYPE: Final = "text/event-stream"
_STREAM_FORMAT_KEY: Final = "stream_format"
_AUDIO_MEDIA_TYPES: Final[Mapping[str, str]] = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
_MP3_PREFIXES: Final = (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")


def _media_type_of(audio: bytes) -> str:
    return "audio/mpeg" if audio.startswith(_MP3_PREFIXES) else "audio/wav"


_UNKNOWN_WAV_SIZE: Final = b"\xff\xff\xff\xff"
_WAV_HEADER_BYTES: Final = 44


class _SpeechEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    audio: str | None = None
    usage: dict[str, object] | None = None  # mutable-ok: pydantic parses the event's JSON object


def _speech_events(body: bytes) -> tuple[_SpeechEvent, ...]:
    def parsed(line: bytes) -> _SpeechEvent | None:
        try:
            return _SpeechEvent.model_validate_json(line.removeprefix(b"data:").strip())
        except ValidationError:
            return None

    return tuple(
        event for line in body.split(b"\n") if line.startswith(b"data:") and (event := parsed(line)) is not None
    )


def _with_wav_sizes(audio: bytes) -> bytes:
    """A streamed WAV leaves its two size fields unknown. The whole file is here, so write the real sizes."""
    streamed: Final = (
        len(audio) >= _WAV_HEADER_BYTES
        and audio[:4] == b"RIFF"
        and audio[36:40] == b"data"
        and audio[40:44] == _UNKNOWN_WAV_SIZE
    )
    if not streamed:
        return audio
    return b"".join(
        (
            audio[:4],
            (len(audio) - 8).to_bytes(4, "little"),
            audio[8:40],
            (len(audio) - _WAV_HEADER_BYTES).to_bytes(4, "little"),
            audio[_WAV_HEADER_BYTES:],
        )
    )


def _token_usage(usage: Mapping[str, object]) -> Usage | None:
    input_tokens: Final = usage.get("input_tokens")
    output_tokens: Final = usage.get("output_tokens")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    return Usage(
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        completion_tokens_details=CompletionTokensDetailsWrapper(audio_tokens=output_tokens),
    )


def _requested_field(request: httpx.Request, field: str) -> str | None:
    try:
        value: Final = _JSON_OBJECT.validate_json(request.content).get(field)
    except ValidationError:
        return None
    return value if isinstance(value, str) else None


class OpenCodeTextToSpeechConfig(BaseTextToSpeechConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER
    SUPPORTED_OPENAI_PARAMS: Final = ("voice", "response_format", "speed", "instructions", "language", "stream_format")

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class contract returns a list
        return list(self.SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: str | Mapping[str, object] | None = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: base class contract returns a dict
        extra: Final = {
            key: value
            for key, value in (kwargs or {}).items()
            if key in ("language", "stream_format") and value is not None
        }
        return (voice if isinstance(voice, str) else None), {**extra, **optional_params}

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class contract returns a plain dict
        import litellm

        resolved_key: Final = opencode_api_key(api_key, self.llm_provider)
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Set OPENCODE_API_KEY or pass api_key for OpenCode audio speech.",
                llm_provider=self.llm_provider,
                model=model,
            )
        return {
            **headers,
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        return ensure_api_route(
            opencode_api_base(api_base, model=model, provider=self.llm_provider).rstrip("/").removesuffix("/v1"),
            "v1/audio/speech",
        )

    def _bills_audio_tokens(self, model: str) -> bool:
        return opencode_model_info(model, self.llm_provider).get("output_cost_per_audio_token") is not None

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> TextToSpeechRequestData:
        request_headers: Final = _STRING_HEADERS.validate_python(
            add_provider_affinity_header(
                headers,
                litellm_params,
                "x-opencode-session",
            )
        )
        return TextToSpeechRequestData(
            dict_body={
                "model": model.removeprefix(f"{self.llm_provider}/"),
                "input": input,
                **({"voice": voice} if voice else {}),
                **optional_params,
                **({_STREAM_FORMAT_KEY: "sse"} if self._bills_audio_tokens(model) else {}),
            },
            headers=request_headers,
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        bills_audio_tokens: Final = self._bills_audio_tokens(model)
        spoken_text: Final = _requested_field(raw_response.request, "input")
        billed_characters: Final = (
            {"billed_characters": len(spoken_text)} if spoken_text is not None and not bills_audio_tokens else {}
        )
        if not bills_audio_tokens and "text/event-stream" not in raw_response.headers.get("content-type", ""):
            character_priced: Final = HttpxBinaryResponseContent(raw_response)
            character_priced.hidden_params = {**character_priced.hidden_params, **billed_characters}
            return character_priced
        events: Final = _speech_events(raw_response.content)
        usage: Final = next((event.usage for event in reversed(events) if event.usage is not None), None)
        if usage is None and bills_audio_tokens:
            raise OpenCodeError(
                status_code=502,
                message=f"OpenCode returned speech for {model} without usage, so the audio cannot be billed.",
                headers=raw_response.headers,
            )
        audio: Final = _with_wav_sizes(b"".join(base64.b64decode(event.audio) for event in events if event.audio))
        media_type: Final = _AUDIO_MEDIA_TYPES.get(
            _requested_field(raw_response.request, "response_format") or "", _media_type_of(audio)
        )
        kept_headers: Final = tuple(
            (name, value)
            for name, value in raw_response.headers.multi_items()
            if name.lower() not in ("content-type", "content-length", "content-encoding", "transfer-encoding")
        )
        speech_response: Final = HttpxBinaryResponseContent(
            httpx.Response(
                status_code=raw_response.status_code,
                headers=httpx.Headers((*kept_headers, ("content-type", media_type))),
                content=audio,
                request=raw_response.request,
            ),
            usage=_token_usage(usage) if usage is not None and bills_audio_tokens else None,
        )
        speech_response.hidden_params = {**speech_response.hidden_params, **billed_characters}
        if usage is not None:
            set_response_cost_in_hidden_params(speech_response, opencode_reported_cost(usage, self.llm_provider))
        return speech_response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: Mapping[str, object] | httpx.Headers,
    ) -> BaseLLMException:
        return OpenCodeError(
            status_code=status_code,
            message=error_message,
            headers=headers if isinstance(headers, httpx.Headers) else dict(headers),
        )
