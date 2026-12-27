import base64
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)

from ..common_utils import (
    unwrap_workers_ai_result,
    workers_ai_headers,
    workers_ai_run_api_base,
    workers_ai_run_url,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent

_PAYLOAD: Final = TypeAdapter(dict[str, object])
_RESULT: Final = TypeAdapter(Mapping[str, object])


class CloudflareTextToSpeechError(BaseLLMException):
    pass


class CloudflareTextToSpeechConfig(BaseTextToSpeechConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class signature returns list
        return ["voice", "response_format"]

    def map_openai_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        voice: object = None,
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: base class signature returns dict
        supported_params: Final = self.get_supported_openai_params(model)
        request_params: Final = {
            key: value for key, value in optional_params.items() if key in supported_params and value is not None
        }
        return (voice if isinstance(voice, str) else None), request_params

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: base class signature returns dict
        return workers_ai_headers(headers, api_key)

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        params_base: Final = litellm_params.get("api_base")
        resolved_base: Final = api_base or (params_base if isinstance(params_base, str) else None)
        return workers_ai_run_url(workers_ai_run_api_base(resolved_base), model)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: base class signature takes dict
    ) -> BaseLLMException:
        return CloudflareTextToSpeechError(message=error_message, status_code=status_code, headers=headers)

    def transform_text_to_speech_request(
        self,
        model: str,
        input: object,
        voice: str | None,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> TextToSpeechRequestData:
        if "melotts" in model:
            return TextToSpeechRequestData(
                dict_body={
                    "prompt": input,
                    **({"lang": voice} if voice else {}),
                }
            )
        response_format: Final = optional_params.get("response_format")
        return TextToSpeechRequestData(
            dict_body={
                "text": input,
                **({"speaker": voice} if voice else {}),
                **({"encoding": response_format} if isinstance(response_format, str) and response_format else {}),
            }
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> "HttpxBinaryResponseContent":
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        if raw_response.status_code >= 400:
            raise self.get_error_class(
                error_message=raw_response.text,
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        content_type: Final = (raw_response.headers.get("content-type") or "").lower()
        if "application/json" not in content_type:
            return HttpxBinaryResponseContent(raw_response)
        payload: Final = _PAYLOAD.validate_json(raw_response.content)
        result: Final = _RESULT.validate_python(unwrap_workers_ai_result(payload))
        audio: Final = result.get("audio")
        if not isinstance(audio, str):
            raise self.get_error_class(
                error_message="Workers AI text-to-speech response carried no audio",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        decoded: Final = httpx.Response(
            status_code=raw_response.status_code,
            content=base64.b64decode(audio),
            headers={"content-type": "audio/mpeg"},
            request=raw_response.request,
        )
        return HttpxBinaryResponseContent(decoded)
