from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, TypeAlias

import httpx

from litellm.exceptions import AuthenticationError, BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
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

_AUDIO_CONFIGS: Final = MappingProxyType(
    {
        "mp3": MappingProxyType({"container": "mp3"}),
        "wav": MappingProxyType({"container": "wav"}),
        "pcm": MappingProxyType({"container": "raw", "encoding": "linear_pcm", "sample_rate": 24000}),
        "opus": MappingProxyType({"container": "ogg"}),
    }
)
_DEFAULT_RESPONSE_FORMAT: Final = "mp3"
_TIMBRE_V3_OPENAI_VOICES: Final = MappingProxyType(
    {
        "alloy": "Shivani",
        "nova": "Lakshmi",
        "shimmer": "Kalpana",
        "coral": "Chetana",
        "sage": "Vasudha",
        "marin": "Riyaa",
        "echo": "Avinash",
        "onyx": "Shubham",
        "fable": "Prakash",
        "ash": "Devansh",
        "ballad": "Yashraj",
        "verse": "Harshad",
        "cedar": "Nitin",
    }
)
_OPENAI_VOICES_BY_MODEL: Final = MappingProxyType(
    {
        "timbre-v2.5": MappingProxyType(
            {
                "alloy": "Nalini",
                "nova": "Bhavna",
                "shimmer": "Yashvi",
                "coral": "Urmila",
                "sage": "Jwala",
                "marin": "Chitra",
                "echo": "Deepak",
                "onyx": "Roopesh",
                "fable": "Vikrant",
                "ash": "Hemraj",
                "ballad": "Jalaj",
                "verse": "Omkar",
                "cedar": "Pranav",
            }
        ),
    }
)
_TIMBRE_V3_SPEED_RANGE: Final = (0.8, 1.2)
_CALLER_FIELDS: Final = ("language", "audio_config")
_KEY_HEADER: Final = "X-API-Key-ID"
_RAW_AUDIO: Final = "application/octet-stream"


def _caller_fields(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    extra_body: Final = as_str_mapping(kwargs.get("extra_body")) or {}
    return {key: value for key in _CALLER_FIELDS if (value := extra_body.get(key, kwargs.get(key))) is not None}


def _audio_config(model: str, response_format: str | None, caller_config: object) -> Mapping[str, object]:
    if response_format is None and caller_config is not None:
        native_config: Final = as_str_mapping(caller_config)
        if native_config is None:
            raise BadRequestError(message="Gnani audio_config must be an object", model=model, llm_provider="gnani")
        return native_config
    mapped: Final = _AUDIO_CONFIGS[response_format or _DEFAULT_RESPONSE_FORMAT]
    if caller_config is None:
        return {**mapped}
    native: Final = as_str_mapping(caller_config)
    if native is None:
        raise BadRequestError(message="Gnani audio_config must be an object", model=model, llm_provider="gnani")
    return {**mapped, **native}


def _gnani_voice(model: str, voice: str) -> str:
    openai_voices: Final = _OPENAI_VOICES_BY_MODEL.get(model.removeprefix("gnani/"), _TIMBRE_V3_OPENAI_VOICES)
    return openai_voices.get(voice.lower(), voice)


def _speed_range(model: str) -> tuple[float, float]:
    try:
        info: Final = get_model_info(model=model.removeprefix("gnani/"), custom_llm_provider="gnani")
    except Exception:  # noqa: BLE001  # get_model_info raises plain Exception for an unmapped model
        return _TIMBRE_V3_SPEED_RANGE
    entry: Final = info.get("provider_specific_entry") or {}
    low: Final = entry.get("gnani_min_speed")
    high: Final = entry.get("gnani_max_speed")
    return _TIMBRE_V3_SPEED_RANGE if low is None or high is None else (low, high)


def _speed_in_range(model: str, speed: object) -> bool:
    if not isinstance(speed, int | float) or isinstance(speed, bool):
        return False
    low, high = _speed_range(model)
    return low <= speed <= high


def _media_type(raw_response: httpx.Response) -> str:
    content_type: Final = next(iter(raw_response.headers.get_list("content-type")), "")
    return content_type.partition(";")[0].strip().lower()


class GnaniTextToSpeechConfig(BaseTextToSpeechConfig):
    endpoint: ClassVar[str] = "inference"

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
        if not isinstance(voice, str) or not voice.strip():
            raise BadRequestError(
                message="Gnani needs voice set to a voice name of the chosen Timbre model",
                model=model,
                llm_provider="gnani",
            )
        caller_kwargs: Final = kwargs or {}
        drops_unsupported: Final = drop_params or drops_unsupported_params(caller_kwargs.get("drop_params"))
        response_format: Final = optional_params.get("response_format")
        supported_format: Final = response_format is None or (
            isinstance(response_format, str) and response_format in _AUDIO_CONFIGS
        )
        unsupported: Final = tuple(
            name
            for name, is_unsupported in (
                (f"response_format={response_format!r}", not supported_format),
                ("instructions", optional_params.get("instructions") is not None),
            )
            if is_unsupported
        )
        if unsupported and not drops_unsupported:
            format_hint: Final = (
                "" if supported_format else f" Supported response_format values: {', '.join(_AUDIO_CONFIGS)}."
            )
            raise UnsupportedParamsError(
                message=(
                    f"Gnani TTS does not support {', '.join(unsupported)}.{format_hint} "
                    "Set drop_params to true to drop unsupported params."
                ),
                model=model,
                llm_provider="gnani",
            )
        fields: Final = _caller_fields(caller_kwargs)
        speed: Final = optional_params.get("speed")
        sends_speed: Final = speed is not None and (not drops_unsupported or _speed_in_range(model, speed))
        return _gnani_voice(model, voice), {
            **({"language": fields["language"]} if "language" in fields else {}),
            "audio_config": _audio_config(
                model,
                response_format
                if isinstance(response_format, str) and supported_format
                else None
                if caller_kwargs.get("stream") is True and response_format is None
                else _DEFAULT_RESPONSE_FORMAT,
                fields.get("audio_config"),
            ),
            **({"speed": speed} if sends_speed else {}),
        }

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: the HTTP handler updates the returned headers
        key: Final = api_key or get_secret_str("GNANI_API_KEY")
        if not key:
            raise AuthenticationError(
                message="Set GNANI_API_KEY or pass api_key for Gnani speech", llm_provider="gnani", model=model
            )
        return {**headers, _KEY_HEADER: key, "Content-Type": "application/json"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> str:
        base: Final = (api_base or get_secret_str("GNANI_API_BASE") or "https://api.vachana.ai").rstrip("/")
        root: Final = base.removesuffix("/api/v1/tts/inference").removesuffix("/api/v1/tts/sse")
        return join_api_base(root, f"api/v1/tts/{self.endpoint}")

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        headers: dict[str, str],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> TextToSpeechRequestData:
        return TextToSpeechRequestData(
            dict_body={**optional_params, "text": input, "model": model, "voice": voice},
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        media_type: Final = _media_type(raw_response)
        if not media_type.startswith("audio/") and media_type != _RAW_AUDIO:
            raise BaseLLMException(
                status_code=502,
                message=f"Gnani answered {raw_response.status_code} with {media_type or 'no content type'} "
                "instead of audio",
                headers=raw_response.headers,
            )
        if media_type == _RAW_AUDIO:
            raw_response.headers["content-type"] = "audio/pcm"  # rebind-ok: httpx exposes headers only as mutable
        return HttpxBinaryResponseContent(raw_response)
