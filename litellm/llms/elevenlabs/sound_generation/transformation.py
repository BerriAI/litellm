from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, TypeAlias
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig, TextToSpeechRequestData
from litellm.secret_managers.main import get_secret_str

from ..common_utils import ElevenLabsException
from ..text_to_speech.transformation import ElevenLabsTextToSpeechConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
else:
    LiteLLMLoggingObj: TypeAlias = object
    HttpxBinaryResponseContent: TypeAlias = object


class _SentSoundGeneration(BaseModel):
    model_config = ConfigDict(frozen=True)

    duration_seconds: float | None = None


class ElevenLabsSoundGenerationConfig(BaseTextToSpeechConfig):
    """Reference: https://elevenlabs.io/docs/api-reference/text-to-sound-effects/convert"""

    SOUND_GENERATION_PATH = "/v1/sound-generation"
    SOUND_PARAMS: ClassVar[tuple[str, ...]] = ("duration_seconds", "loop", "prompt_influence")
    UNSUPPORTED_OPENAI_PARAMS: ClassVar[frozenset[str]] = frozenset({"speed", "instructions"})
    NO_OP_VALUES: ClassVar[Mapping[str, object]] = {"speed": 1.0}

    # ElevenLabs charges an effect without duration_seconds a flat price, whatever length it picks. The character-cost
    # response header read 100 for a 0.5 s and for a 30 s effect, and 20 per requested second (live, 2026-12-31).
    SECONDS_BILLED_WITHOUT_DURATION: ClassVar[float] = 5.0

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseTextToSpeechConfig declares list
        return ["voice", "response_format"]

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        voice: str | dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        drop_params: bool = False,
        kwargs: dict[str, object] | None = None,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        caller_kwargs: Final = {} if kwargs is None else kwargs
        unsupported: Final = tuple(
            f"{key}={value!r}"
            for key, value in optional_params.items()
            if key in self.UNSUPPORTED_OPENAI_PARAMS and value not in (None, self.NO_OP_VALUES.get(key))
        )
        if unsupported and not (drop_params or drops_unsupported_params(caller_kwargs.get("drop_params"))):
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=(
                    f"ElevenLabs sound generation does not support {', '.join(unsupported)}. "
                    "Set drop_params to true to drop them."
                ),
            )

        response_format: Final = optional_params.get("response_format")
        query: Final = (
            {"output_format": ElevenLabsTextToSpeechConfig.FORMAT_MAPPINGS.get(response_format, response_format)}
            if isinstance(response_format, str)
            else {}
        )
        query_key: Final = ElevenLabsTextToSpeechConfig.ELEVENLABS_QUERY_PARAMS_KEY
        if kwargs is not None:
            kwargs[query_key] = query  # rebind-ok: speech() reads it back
        sound_params: Final = {
            key: caller_kwargs[key] for key in self.SOUND_PARAMS if caller_kwargs.get(key) is not None
        }
        return None, {**sound_params, **(as_str_mapping(caller_kwargs.get("extra_body")) or {})}

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        return ElevenLabsTextToSpeechConfig().validate_environment(headers, model, api_key, api_base)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> BaseLLMException:
        return ElevenLabsException(message=error_message, status_code=status_code, headers=headers)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> str:
        base_url: Final = api_base or get_secret_str("ELEVENLABS_API_BASE") or ElevenLabsTextToSpeechConfig.TTS_BASE_URL
        url: Final = join_api_base(base_url, self.SOUND_GENERATION_PATH)
        query: Final = as_str_mapping(litellm_params.get(ElevenLabsTextToSpeechConfig.ELEVENLABS_QUERY_PARAMS_KEY))
        return f"{url}?{urlencode(query)}" if query else url

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
        headers: dict[str, object],  # mutable-ok: signature fixed by BaseTextToSpeechConfig
    ) -> TextToSpeechRequestData:
        return TextToSpeechRequestData(
            dict_body={**optional_params, "text": input, "model_id": model},
            headers={"Content-Type": "application/json"},
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        requested: Final = _SentSoundGeneration.model_validate_json(raw_response.request.content).duration_seconds
        billed_seconds: Final = self.SECONDS_BILLED_WITHOUT_DURATION if requested is None else requested
        audio: Final = HttpxBinaryResponseContent(raw_response)
        audio.hidden_params = {**audio.hidden_params, "billed_seconds": billed_seconds}
        return audio
