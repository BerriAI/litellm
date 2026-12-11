"""
XAI Text-to-Speech transformation

Maps the OpenAI TTS spec to the xAI TTS API (POST /v1/tts).
Reference: https://docs.x.ai/developers/model-capabilities/audio/text-to-speech
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import httpx
from httpx import Headers
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import XAI_API_BASE
from litellm.exceptions import BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import ensure_api_route, join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.llms.xai.common_utils import XAIModelInfo
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent

_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_PROVIDER: Final = "xai"
_DEFAULT_VOICE: Final = "eve"
_DEFAULT_LANGUAGE: Final = "auto"
_SPEED_RANGE: Final = (0.7, 1.5)

# Codecs the xAI API accepts. OpenAI's "opus", "aac" and "flac" have no xAI equivalent.
_SUPPORTED_CODECS: Final = ("mp3", "wav", "pcm", "mulaw", "alaw")

# `output_format` sub-fields and body fields that map one to one from an optional param.
# `with_timestamps` and `replace` are not forwarded: the first changes the response from raw
# audio bytes to a JSON envelope, the second is a follow-up.
_OUTPUT_FORMAT_FIELDS: Final = ("sample_rate", "bit_rate")
_PASSTHROUGH_FIELDS: Final = ("text_normalization", "optimize_streaming_latency")
_UNSUPPORTED_XAI_FIELDS: Final = ("with_timestamps", "replace")


class XAIException(BaseLLMException):
    """Custom exception for xAI text-to-speech errors"""


def _voice_id(voice: str | Mapping[str, object] | None) -> str:
    if isinstance(voice, Mapping):
        candidates: Final = (
            value.strip()
            for key in ("voice_id", "id", "name")
            if isinstance(value := voice.get(key), str) and value.strip()
        )
        return next(candidates, _DEFAULT_VOICE)
    if isinstance(voice, str) and voice.strip():
        return voice.strip()
    return _DEFAULT_VOICE


def _as_object(value: object) -> Mapping[str, object]:
    """The value as a string-keyed mapping, or an empty one when it is not a mapping."""
    return _OBJECT.validate_python(value) if isinstance(value, Mapping) else {}


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _speed_fields(model: str, speed: object) -> Mapping[str, object]:
    if speed is None:
        return {}
    low, high = _SPEED_RANGE
    value: Final = _as_float(speed)
    if value is None or not low <= value <= high:
        raise BadRequestError(
            message=f"xAI TTS speed must be a number between {low} and {high}, got {speed!r}",
            model=model,
            llm_provider=_PROVIDER,
        )
    return {"speed": value}


def _codec_fields(model: str, response_format: object, drops_unsupported: bool) -> Mapping[str, object]:
    if not isinstance(response_format, str):
        return {}
    codec: Final = response_format.strip().lower()
    if codec in _SUPPORTED_CODECS:
        return {"codec": codec}
    if drops_unsupported:
        verbose_logger.warning(
            "xAI TTS does not support response_format=%r. Dropping it, the API default (mp3) is used.",
            response_format,
        )
        return {}
    raise UnsupportedParamsError(
        message=(
            f"xAI TTS does not support response_format={response_format!r}. "
            f"Supported values: {', '.join(_SUPPORTED_CODECS)}. "
            "Set drop_params to true to drop unsupported params."
        ),
        model=model,
        llm_provider=_PROVIDER,
    )


def _reject_instructions(model: str, instructions: object, drops_unsupported: bool) -> None:
    if instructions is None:
        return
    if drops_unsupported:
        verbose_logger.warning("xAI TTS does not support `instructions`. Dropping it.")
        return
    raise UnsupportedParamsError(
        message=(
            "xAI TTS does not support instructions. Use speech tags in the input text instead, "
            "or set drop_params to true to drop unsupported params."
        ),
        model=model,
        llm_provider=_PROVIDER,
    )


def _lookup(name: str, sources: Sequence[Mapping[str, object]]) -> object:
    """First non-None value of `name`, searching the sources in priority order."""
    return next((source[name] for source in sources if source.get(name) is not None), None)


class XAITextToSpeechConfig(BaseTextToSpeechConfig):
    """
    Configuration for xAI Text-to-Speech

    Reference: https://docs.x.ai/developers/model-capabilities/audio/text-to-speech

    The API takes no model field: the LiteLLM model name (for example `xai/grok-tts`)
    only selects the provider and the price row.
    """

    TTS_ENDPOINT_PATH = "/tts"

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class signature returns list
        """
        The OpenAI TTS parameters xAI supports
        """
        return ["voice", "response_format", "speed"]

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: str | Mapping[str, object] | None = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: base class signature returns dict
        """
        Map OpenAI parameters to xAI TTS parameters.

        The returned params use the xAI field names. `language` is read from the optional params,
        then the caller's top-level kwargs, then `extra_body`, and defaults to "auto".
        """
        caller_kwargs: Final[Mapping[str, object]] = kwargs if kwargs is not None else {}
        extra_bodies: Final = tuple(_as_object(holder.get("extra_body")) for holder in (optional_params, caller_kwargs))
        output_format: Final = _lookup("output_format", (optional_params, caller_kwargs, *extra_bodies))
        nested_format: Final = _as_object(output_format)
        sources: Final = (optional_params, caller_kwargs, *extra_bodies)
        drops_unsupported: Final = drop_params or bool(litellm.drop_params)

        _reject_instructions(model, optional_params.get("instructions"), drops_unsupported)
        for name in _UNSUPPORTED_XAI_FIELDS:
            if _lookup(name, sources) is not None:
                verbose_logger.warning("xAI TTS `%s` is not supported through LiteLLM yet. Dropping it.", name)

        language: Final = _lookup("language", sources)
        passthrough: Final = {
            name: value
            for name in (*_OUTPUT_FORMAT_FIELDS, *_PASSTHROUGH_FIELDS)
            if (value := _lookup(name, (*sources, nested_format))) is not None
        }
        mapped: Final = {
            **({"codec": nested_format["codec"]} if nested_format.get("codec") is not None else {}),
            **_codec_fields(model, optional_params.get("response_format"), drops_unsupported),
            **_speed_fields(model, optional_params.get("speed")),
            "language": language.strip() if isinstance(language, str) and language.strip() else _DEFAULT_LANGUAGE,
            **passthrough,
        }
        return _voice_id(voice), mapped

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: base class signature takes and returns dict
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: base class signature takes and returns dict
        """
        Validate xAI environment and set up authentication headers
        """
        resolved_key: Final = XAIModelInfo.get_api_key(api_key) or litellm.api_key
        if resolved_key is None:
            raise ValueError("xAI API key is required. Set XAI_API_KEY environment variable or pass api_key parameter.")

        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | Headers,  # mutable-ok: base class signature takes dict
    ) -> BaseLLMException:
        return XAIException(message=error_message, status_code=status_code, headers=headers)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Construct the xAI TTS endpoint URL: <api_base>/v1/tts
        """
        base_url: Final = api_base or get_secret_str("XAI_API_BASE") or XAI_API_BASE
        return join_api_base(ensure_api_route(base_url, "v1"), self.TTS_ENDPOINT_PATH)

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> TextToSpeechRequestData:
        """
        Build the xAI TTS request body. No `model` field is sent: the API does not take one.
        """
        params: Final = optional_params
        output_format: Final = {
            name: params[name] for name in ("codec", *_OUTPUT_FORMAT_FIELDS) if params.get(name) is not None
        }
        request_body: Final = {
            "text": input,
            "voice_id": _voice_id(voice),
            "language": params.get("language") or _DEFAULT_LANGUAGE,
            **({"output_format": output_format} if output_format else {}),
            **{name: params[name] for name in ("speed", *_PASSTHROUGH_FIELDS) if params.get(name) is not None},
        }

        return TextToSpeechRequestData(
            dict_body=request_body,
            headers={"Content-Type": "application/json"},
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> "HttpxBinaryResponseContent":
        """
        The xAI API returns the raw audio bytes with the codec's Content-Type.
        """
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        if raw_response.status_code >= 400:
            raise XAIException(
                status_code=raw_response.status_code,
                message=raw_response.text,
                headers=raw_response.headers,
            )
        return HttpxBinaryResponseContent(raw_response)
