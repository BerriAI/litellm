"""
AirCaps AI speech to text (A5S Async v1) on its OpenAI-compatible `/v1/audio/transcriptions` endpoint.

API reference: https://aircaps.ai/docs/guides/openai-compatibility
"""

from collections.abc import Mapping, Sequence
from typing import Final

from httpx import Headers, Response
from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._version import version as litellm_version
from litellm.constants import AIRCAPS_DEFAULT_API_BASE
from litellm.exceptions import AuthenticationError, BadRequestError, UnsupportedParamsError
from litellm.litellm_core_utils.audio_utils.transcription_streaming import transcription_stream_flag
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.utils import FileTypes, TranscriptionResponse, TranscriptionUsageDurationObject

_REFUSED_OPTIONS: Final = (
    "stream",
    "languages",
    "keywords",
    "prompt",
    "temperature",
    "chunking_strategy",
    "include",
    "known_speaker_names",
    "known_speaker_references",
    "url",
    "source_url",
    "audio_url",
    "accurate_timestamping",
    "alignment_mode",
)
_TRUE_FALSE_REFUSED_OPTIONS: Final = frozenset(("stream", "accurate_timestamping"))
_OFF_VALUES: Final = {"alignment_mode": "speech"}
_SENT_OPTIONS: Final = ("language", "timestamp_granularities", "keyterms", "diarize", "smart_format", "large_meeting")
_LIST_OPTIONS: Final = frozenset(("timestamp_granularities", "keyterms"))
_TRUE_FALSE_SENT_OPTIONS: Final = frozenset(("diarize", "smart_format", "large_meeting"))
_RESPONSE_FORMATS: Final = ("json", "text", "verbose_json")
_FORM_FIELD_NAMES: Final = {"timestamp_granularities": "timestamp_granularities[]"}
_OBJECT_TUPLE: Final = TypeAdapter(tuple[object, ...])
_STRING_OBJECT_DICT: Final = TypeAdapter(dict[str, object])
_VERBOSE_RESPONSE_FIELDS: Final = ("task", "language", "duration", "segments", "words")
_UNANSWERED: Final = {408: "the request timed out", 500: "no response was received"}


class AirCapsAudioTranscriptionError(BaseLLMException):
    pass


class _AirCapsErrorDetail(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    message: str


class _AirCapsErrorBody(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    error: _AirCapsErrorDetail


class _AirCapsTranscription(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    text: str
    usage: TranscriptionUsageDurationObject | None = None


def _refusal_reason(error_body: str) -> str | None:
    try:
        return _AirCapsErrorBody.model_validate_json(error_body).error.message
    except ValidationError:
        return None


def aircaps_error_message(error_body: str, status_code: int) -> str:
    """AirCaps AI explains a refusal in `error.message`. Any other body is left out of the message."""
    reason: Final = _refusal_reason(error_body)
    return f"AirCaps AI error (HTTP {status_code})" + ("" if reason is None else f": {reason}")


def _base_name(filename: object) -> str:
    """The upload's file name without its folders, whichever separator they use."""
    name: Final = filename.replace("\\", "/").rsplit("/", 1)[-1] if isinstance(filename, str) else ""
    return name or "audio.wav"


def _plain_name(name: str) -> str:
    """`chunking_strategy[type]`, as the proxy passes a structured value, is the option `chunking_strategy`."""
    return name.split("[", 1)[0]


def _is_blank(value: object) -> bool:
    """`None` or blank text."""
    return value is None or (isinstance(value, str) and not value.strip())


def _is_unset(value: object) -> bool:
    """Nothing was set: `None`, blank text, or a list holding nothing but those."""
    if isinstance(value, (list, tuple)):
        return all(_is_blank(item) for item in _OBJECT_TUPLE.validate_python(value))
    return _is_blank(value)


def _set_items(value: object) -> tuple[object, ...]:
    """The values an option holds. The proxy turns a form field named `diarize[]` into a list of them."""
    items: Final = _OBJECT_TUPLE.validate_python(value) if isinstance(value, (list, tuple)) else (value,)
    return tuple(item for item in items if not _is_blank(item))


def _read_as_boolean(value: object) -> bool | None:
    """Text, with the spaces around it left out, or a number, read with the reader LiteLLM uses for `stream`:
    `False`, `0` and text such as `"false"` or `"off"` are false. The proxy passes every form field as text.
    `None` when the value is not a boolean at all."""
    if isinstance(value, str):
        return transcription_stream_flag(value.strip())
    return transcription_stream_flag(value) if isinstance(value, (bool, int, float)) else None


def _scalar_text(value: object) -> str | None:
    """A value as the text of a form field: text, a number, true or false. `None` for anything else.

    The value itself is used, since `str()` of an Enum built on `str`, `int` or `float` can be its member name."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, int):
        return int.__repr__(value)
    return float.__repr__(value) if isinstance(value, float) else None


def _option_text(name: str, value: object) -> str | None:
    """One value of a sent option as text. A true/false option is sent as `true` or `false` for every form LiteLLM
    reads as a boolean, since AirCaps AI takes only those and `1` or `0`."""
    read: Final = _read_as_boolean(value) if name in _TRUE_FALSE_SENT_OPTIONS else None
    return _scalar_text(value if read is None else read)


def _form_value(name: str, value: object) -> str | list[str] | None:  # mutable-ok: httpx repeats a field per item
    """The text to send for an option, or `None` when its value cannot be sent. Only a list option takes more than
    one value."""
    items: Final = tuple(_option_text(name, item) for item in _set_items(value))
    texts: Final = [item for item in items if item is not None]
    if len(texts) != len(items) or (len(texts) != 1 and name not in _LIST_OPTIONS):
        return None
    return texts if isinstance(value, (list, tuple)) and name in _LIST_OPTIONS else texts[0]


def _is_asked_for(name: str, value: object) -> bool:
    """Whether a set value asks for an option AirCaps AI cannot honour. Its off value does not: any value read as
    false for a true/false option (`stream=False` is the complete transcript AirCaps AI already returns), and
    `speech` for `alignment_mode`. A value that is not a boolean at all counts as asking."""
    if name in _TRUE_FALSE_REFUSED_OPTIONS:
        return any(_read_as_boolean(item) is not False for item in _set_items(value))
    return name not in _OFF_VALUES or any(_scalar_text(item) != _OFF_VALUES[name] for item in _set_items(value))


def _is_set(name: str, value: object) -> bool:
    """Whether a caller set an option. A `response_format` that is a list counts even when the list is empty, so
    that it is refused: it has to be text, and the proxy fails on a list after the request has been sent."""
    return not _is_unset(value) or (name == "response_format" and isinstance(value, (list, tuple)))


def _dropped_names(additional_drop_params: object) -> frozenset[str]:
    """The options `additional_drop_params` names. `response_format` is never dropped, since the caller, and the
    proxy, shape the answer by the format asked for."""
    if not isinstance(additional_drop_params, (list, tuple)):
        return frozenset()
    names: Final = _OBJECT_TUPLE.validate_python(additional_drop_params)
    return frozenset(_plain_name(name) for name in names if isinstance(name, str)) - {"response_format"}


def _set_options(given: Mapping[str, object], dropped: frozenset[str]) -> Mapping[str, object]:
    """The options a caller set, without the ones `additional_drop_params` names. `keyterms[]` is `keyterms`."""
    return {
        name.removesuffix("[]"): value
        for name, value in given.items()
        if _is_set(name.removesuffix("[]"), value) and _plain_name(name) not in dropped
    }


class AirCapsAudioTranscriptionConfig(BaseAudioTranscriptionConfig):
    @property
    def custom_llm_provider(self) -> str:
        return litellm.LlmProviders.AIRCAPS.value

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: base class signature returns list
        return ["language", "response_format", "timestamp_granularities"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: base class signature returns dict
        supported_params: Final = self.get_supported_openai_params(model)
        # Options are checked in `transform_audio_transcription_request`, which also sees `extra_body`.
        return {
            **optional_params,
            **{k: v for k, v in non_default_params.items() if k in supported_params},
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return join_api_base(api_base or AIRCAPS_DEFAULT_API_BASE, "audio/transcriptions")

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: base class signature takes and returns dict
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: base class signature returns dict
        resolved_key: Final = api_key or get_secret_str("AIRCAPS_API_KEY")
        if not resolved_key:
            raise AuthenticationError(
                message="AirCaps AI API key not found. Pass `api_key=...` or set the AIRCAPS_API_KEY environment "
                "variable.",
                llm_provider=self.custom_llm_provider,
                model=model,
            )
        return {
            **headers,
            "Authorization": f"Bearer {resolved_key}",
            "X-AirCaps-Client": "litellm",
            "X-AirCaps-Client-Version": litellm_version,
        }

    def _bad_request(self, model: str, message: str) -> BadRequestError:
        return BadRequestError(message=message, model=model, llm_provider=self.custom_llm_provider)

    def _unsupported(self, model: str, message: str) -> UnsupportedParamsError:
        return UnsupportedParamsError(message=message, model=model, llm_provider=self.custom_llm_provider)

    def _extra_body_fields(self, model: str, extra_body: object) -> Mapping[str, object]:
        if _is_unset(extra_body):
            return {}
        try:
            return _STRING_OBJECT_DICT.validate_python(extra_body)
        except ValidationError:
            raise self._bad_request(model, "AirCaps AI `extra_body` must be an object whose keys are strings") from None

    def _form_fields(
        self, model: str, options: Mapping[str, object], drop_params: bool
    ) -> Mapping[str, str | list[str]]:  # mutable-ok: httpx repeats a field per item
        """Checks the options a caller set, on the call or in `extra_body`, and returns the form fields to send.

        - `response_format` other than `json`, `text` and `verbose_json` is refused, also under `drop_params`: the
          caller, and the proxy, shape the answer by the format asked for. `text` is asked for as `json`, which
          carries the same transcript plus the billed `usage`.
        - An option in `_REFUSED_OPTIONS` is refused by name, or left out under `drop_params`. AirCaps AI has no
          equivalent for the OpenAI ones, LiteLLM always uploads the audio as `file`, which AirCaps AI refuses
          together with an audio URL, and accurate word timestamps are billed at a rate LiteLLM cannot tell from
          the answer.
        - An option in `_SENT_OPTIONS` is sent. Nothing else is.

        LiteLLM's shared check runs first. Unless `drop_params` is on, it has already refused a `prompt` or
        `temperature` set on the call, and a `stream` that is not a boolean."""
        indexed: Final = sorted(
            name for name in options if "[" in name and _plain_name(name) in (*_SENT_OPTIONS, "response_format")
        )
        if indexed:
            raise self._bad_request(
                model,
                f"AirCaps AI does not read {', '.join(f'`{name}`' for name in indexed)}. Use the plain name of the "
                "option, or `name[]` for each item of a list",
            )
        given_format: Final = options.get("response_format")
        response_format: Final = _scalar_text(given_format)
        if given_format is not None and response_format not in _RESPONSE_FORMATS:
            raise self._unsupported(
                model,
                f"AirCaps AI does not support response_format={given_format!r}. Supported values: "
                f"{', '.join(_RESPONSE_FORMATS)}. `drop_params` does not drop it, because it decides the shape of "
                "the answer.",
            )
        asked_for: Final = tuple(
            refused
            for refused in _REFUSED_OPTIONS
            if any(_plain_name(name) == refused and _is_asked_for(refused, value) for name, value in options.items())
        )
        if asked_for and not drop_params:
            raise self._unsupported(
                model,
                f"Setting {', '.join(f'`{name}`' for name in asked_for)} is not supported by aircaps. To drop it "
                "from the call, set `litellm.drop_params = True`.",
            )
        sent: Final = {name: _form_value(name, options[name]) for name in _SENT_OPTIONS if name in options}
        malformed: Final = tuple(f"`{name}`" for name, text in sent.items() if text is None)
        if malformed:
            raise self._bad_request(
                model,
                f"AirCaps AI {', '.join(malformed)} must be text, a number, true or false. "
                f"{' and '.join(f'`{name}`' for name in sorted(_LIST_OPTIONS))} also take a list of those",
            )
        return {
            **(
                {"response_format": "json" if response_format == "text" else response_format} if response_format else {}
            ),
            **{_FORM_FIELD_NAMES.get(name, name): text for name, text in sent.items() if text},
        }

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        # `extra_body` never passes through `map_openai_params`, so the options set there and the ones set on the
        # call are merged first and checked together. The call's own win.
        dropped: Final = _dropped_names(optional_params.get("additional_drop_params"))
        options: Final[Mapping[str, object]] = {
            **_set_options(self._extra_body_fields(model, optional_params.get("extra_body")), dropped),
            **_set_options(optional_params, dropped),
        }
        form_data: Final[dict[str, str | list[str]]] = {  # mutable-ok: httpx multipart takes a dict of fields
            "model": model,
            **self._form_fields(model, options, drops_unsupported_params(litellm_params.get("drop_params"))),
        }
        processed_audio: Final = process_audio_file(audio_file)
        files: Final = {
            "file": (
                _base_name(processed_audio.filename),
                processed_audio.file_content,
                processed_audio.content_type,
            )
        }
        return AudioTranscriptionRequestData(data=form_data, files=files)

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        try:
            body: Final = _STRING_OBJECT_DICT.validate_json(raw_response.content)
            payload: Final = _AirCapsTranscription.model_validate(body)
        except ValidationError:
            raise AirCapsAudioTranscriptionError(
                message="AirCaps AI returned a transcription response LiteLLM could not read",
                status_code=502,
                headers=raw_response.headers,
            ) from None
        return TranscriptionResponse(
            text=payload.text,
            usage=payload.usage,
            languages=None,
            **{k: body[k] for k in _VERBOSE_RESPONSE_FIELDS if k in body},
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | Headers,  # mutable-ok: base class signature takes dict
    ) -> BaseLLMException:
        # LiteLLM reports a request AirCaps AI never answered here too: with no headers, as a 408 or a 500, and with
        # its own text where a reply's body would be.
        answered: Final = bool(headers) or _refusal_reason(error_message) is not None
        unanswered: Final = None if answered else _UNANSWERED.get(status_code)
        return AirCapsAudioTranscriptionError(
            message=aircaps_error_message(error_message, status_code)
            if unanswered is None
            else f"AirCaps AI did not answer: {unanswered}",
            status_code=status_code,
            headers=headers,
        )
