import ipaddress
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import urlsplit

import httpx
from pydantic import TypeAdapter

from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params, loads_json_object
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig, TextToSpeechRequestData
from litellm.secret_managers.main import get_secret_str
from litellm.utils import get_model_info

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    LiteLLMLoggingObj: TypeAlias = object
    HttpxBinaryResponseContent: TypeAlias = object

_PROVIDER: Final = "free-elevenlabs"
_DEFAULT_API_BASE: Final = "http://127.0.0.1:8790/v1"
_DEFAULT_MODEL: Final = "tts-1"
_DEFAULT_VOICE: Final = "alloy"
_DEFAULT_RESPONSE_FORMAT: Final = "mp3"
_SERVER_MODEL_KEY: Final = "__free_elevenlabs_server_model__"
_FALLBACK_SERVER_MODELS: Final = frozenset(
    {_DEFAULT_MODEL, "tts-1-hd", "auto", _PROVIDER, "google", "azure", "edge", "kokoro", "piper"}
)
_AUDIO_FORMATS: Final = frozenset({"mp3", "wav", "opus", "flac", "pcm"})
_SUBTITLE_FORMATS: Final = frozenset({"srt", "vtt"})
_SUPPORTED_RESPONSE_FORMATS: Final = _AUDIO_FORMATS | _SUBTITLE_FORMATS
_ACCEPTED_MEDIA_TYPES: Final = frozenset({"application/octet-stream", "application/x-subrip", "text/plain", "text/vtt"})
_VOICE_KEYS: Final = ("voice_id", "id", "name")
_OBJECT_LIST: Final = TypeAdapter(list[object])


class FreeElevenLabsException(BaseLLMException):
    pass


def _configured_api_base() -> str:
    return get_secret_str("FREE_ELEVENLABS_API_BASE") or _DEFAULT_API_BASE


def _origin(base: str) -> tuple[str, str, int] | None:
    parts: Final = urlsplit(base)
    try:
        port: Final = parts.port
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    scheme: Final = parts.scheme.lower()
    return scheme, parts.hostname.lower(), port if port is not None else (443 if scheme == "https" else 80)


def _is_loopback_host(hostname: str) -> bool:
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _validated_api_base(model: str, base: str) -> str:
    origin: Final = _origin(base)
    if origin is None:
        raise BadRequestError(
            message="Free ElevenLabs api_base must be an http or https URL with a host",
            model=model,
            llm_provider=_PROVIDER,
        )
    scheme, hostname, _port = origin
    if scheme == "http" and not _is_loopback_host(hostname):
        raise BadRequestError(
            message=(
                "Free ElevenLabs api_base must use https for a remote host. "
                "Cleartext http is only allowed for a loopback host"
            ),
            model=model,
            llm_provider=_PROVIDER,
        )
    return base


def _environment_key_applies(api_base: str | None) -> bool:
    effective_origin: Final = _origin(api_base or _configured_api_base())
    return effective_origin is not None and effective_origin == _origin(_configured_api_base())


def _bare_model(model: str) -> str:
    return model.strip().removeprefix(f"{_PROVIDER}/").removeprefix("free_elevenlabs/")


def _voice_candidate(voice_mapping: Mapping[str, object], key: str) -> str | None:
    candidate: Final = voice_mapping.get(key)
    return candidate.strip() if isinstance(candidate, str) and candidate.strip() else None


def _explicit_voice(model: str, voice: str | Mapping[str, object] | None) -> str | None:
    if voice is None:
        return None
    if isinstance(voice, str):
        return voice.strip() or None
    voice_mapping: Final = as_str_mapping(voice)
    if voice_mapping is not None:
        mapped_voice: Final = next(
            (candidate for key in _VOICE_KEYS if (candidate := _voice_candidate(voice_mapping, key)) is not None),
            None,
        )
        if mapped_voice is not None:
            return mapped_voice
    raise BadRequestError(
        message="Free ElevenLabs voice must be a voice name or an object with voice_id, id, or name",
        model=model,
        llm_provider=_PROVIDER,
    )


def _is_server_model(bare_model: str) -> bool:
    try:
        get_model_info(model=bare_model, custom_llm_provider=_PROVIDER)
    except Exception:  # noqa: BLE001  # get_model_info raises plain Exception for an unmapped model
        return bare_model.lower() in _FALLBACK_SERVER_MODELS
    return True


def _server_model_and_voice(model: str, voice: str | Mapping[str, object] | None) -> tuple[str, str]:
    bare_model: Final = _bare_model(model) or _DEFAULT_MODEL
    explicit_voice: Final = _explicit_voice(model, voice)
    if _is_server_model(bare_model):
        return bare_model.lower(), explicit_voice or _DEFAULT_VOICE
    if explicit_voice is None:
        return _DEFAULT_MODEL, bare_model
    return bare_model, explicit_voice


def _normalized_response_format(value: object) -> str | None:
    if isinstance(value, str) and value.strip().lower() in _SUPPORTED_RESPONSE_FORMATS:
        return value.strip().lower()
    return None


def _numeric_speed(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _timestamps_requested(optional_params: Mapping[str, object], kwargs: Mapping[str, object]) -> bool:
    extra_body: Final = as_str_mapping(kwargs.get("extra_body")) or {}
    return bool(optional_params.get("timestamps") or kwargs.get("timestamps") or extra_body.get("timestamps"))


def _media_type(raw_response: httpx.Response) -> str:
    content_type: Final = next(iter(raw_response.headers.get_list("content-type")), "")
    return content_type.partition(";")[0].strip().lower()


def _failure_text(failures: object) -> str:
    if not isinstance(failures, list):
        return ""
    return ", ".join(
        failure for failure in _OBJECT_LIST.validate_python(failures) if isinstance(failure, str) and failure.strip()
    )


def _validation_item_message(item: object) -> str:
    mapping: Final = as_str_mapping(item)
    if mapping is None:
        return ""
    message: Final = mapping.get("msg") or mapping.get("message")
    return message.strip() if isinstance(message, str) else ""


def _validation_message(detail: Sequence[object]) -> str:
    messages: Final = tuple(message for item in detail if (message := _validation_item_message(item)))
    return ", ".join(messages)


def _detail_message(error_message: str) -> str:
    payload: Final = loads_json_object(error_message)
    if payload is None:
        return error_message
    detail: Final = payload.get("detail")
    if isinstance(detail, str) and detail.strip():
        return detail
    detail_mapping: Final = as_str_mapping(detail)
    if detail_mapping is not None:
        message: Final = detail_mapping.get("message")
        failures: Final = _failure_text(detail_mapping.get("failures"))
        if isinstance(message, str) and message.strip():
            return f"{message}: {failures}" if failures else message
    if isinstance(detail, list):
        validation_message: Final = _validation_message(_OBJECT_LIST.validate_python(detail))
        if validation_message:
            return validation_message
    payload_message: Final = payload.get("message")
    return payload_message if isinstance(payload_message, str) and payload_message.strip() else error_message


class FreeElevenLabsTextToSpeechConfig(BaseTextToSpeechConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseTextToSpeechConfig declares list
        return ["voice", "response_format", "speed"]

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        voice: str | dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        drop_params: bool = False,
        kwargs: dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: callers mutate the returned params downstream
        caller_kwargs: Final = kwargs or {}
        drops_unsupported: Final = drop_params or drops_unsupported_params(caller_kwargs.get("drop_params"))
        response_format_value: Final = optional_params.get("response_format")
        response_format: Final = _normalized_response_format(response_format_value)
        speed_value: Final = optional_params.get("speed")
        numeric_speed: Final = _numeric_speed(speed_value)
        timestamps_requested: Final = _timestamps_requested(optional_params, caller_kwargs)
        unsupported: Final = tuple(
            name
            for name, is_unsupported in (
                (
                    f"response_format={response_format_value!r}",
                    response_format_value is not None and response_format is None,
                ),
                ("instructions", optional_params.get("instructions") is not None),
                (f"speed={speed_value!r}", speed_value is not None and numeric_speed is None),
                ("timestamps", timestamps_requested),
            )
            if is_unsupported
        )
        if unsupported and not drops_unsupported:
            hints: Final = tuple(
                hint
                for hint, applies in (
                    (
                        f"Supported response_format values are {', '.join(sorted(_SUPPORTED_RESPONSE_FORMATS))}.",
                        response_format_value is not None and response_format is None,
                    ),
                    ("Use response_format srt or vtt when subtitles are needed.", timestamps_requested),
                )
                if applies
            )
            raise UnsupportedParamsError(
                message=(
                    f"Free ElevenLabs TTS does not support {', '.join(unsupported)}. "
                    f"{' '.join(hints)} Set drop_params to true to drop unsupported params."
                ),
                model=model,
                llm_provider=_PROVIDER,
            )
        server_model, resolved_voice = _server_model_and_voice(model, voice)
        return resolved_voice, {
            _SERVER_MODEL_KEY: server_model,
            "response_format": response_format or _DEFAULT_RESPONSE_FORMAT,
            **({"speed": numeric_speed} if numeric_speed is not None else {}),
        }

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: the HTTP handler updates the returned headers
        environment_key: Final = (
            get_secret_str("FREE_ELEVENLABS_API_KEY") if _environment_key_applies(api_base) else None
        )
        key: Final = api_key or environment_key
        return {**headers, "Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> str:
        base: Final = _validated_api_base(model, api_base or _configured_api_base())
        path: Final = urlsplit(base).path.rstrip("/")
        if path.endswith("/audio/speech"):
            return base.rstrip("/")
        if path.endswith("/v1/audio"):
            return join_api_base(base, "speech")
        if path.endswith("/v1"):
            return join_api_base(base, "audio/speech")
        return join_api_base(base, "v1/audio/speech")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> TextToSpeechRequestData:
        mapped_model: Final = optional_params.get(_SERVER_MODEL_KEY)
        model_and_voice: Final = (
            (mapped_model.strip(), voice or _DEFAULT_VOICE)
            if isinstance(mapped_model, str) and mapped_model.strip()
            else _server_model_and_voice(model, voice)
        )
        server_model, resolved_voice = model_and_voice
        numeric_speed: Final = _numeric_speed(optional_params.get("speed"))
        return TextToSpeechRequestData(
            dict_body={
                "model": server_model,
                "input": input,
                "voice": resolved_voice,
                "response_format": _normalized_response_format(optional_params.get("response_format"))
                or _DEFAULT_RESPONSE_FORMAT,
                **({"speed": numeric_speed} if numeric_speed is not None else {}),
            },
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        media_type: Final = _media_type(raw_response)
        if not media_type.startswith("audio/") and media_type not in _ACCEPTED_MEDIA_TYPES:
            raise FreeElevenLabsException(
                status_code=502,
                message=(
                    f"Free ElevenLabs answered {raw_response.status_code} with "
                    f"{media_type or 'no content type'} instead of audio"
                ),
                headers=raw_response.headers,
            )
        return HttpxBinaryResponseContent(raw_response)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> FreeElevenLabsException:
        message: Final = (
            f"Free ElevenLabs request failed with status {status_code}"
            if status_code >= 500
            else _detail_message(error_message)
        )
        return FreeElevenLabsException(
            status_code=status_code,
            message=message,
            headers=headers,
        )
