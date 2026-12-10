from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, TypeAlias

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.videos.async_task_utils import OPENROUTER_VIDEO_FIELDS
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider

from ..common_utils import BosonException, boson_api_base, boson_api_key

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
else:
    LiteLLMLoggingObj: TypeAlias = object
    HTTPHandler: TypeAlias = object

_FIELDS: Final = TypeAdapter(dict[str, object])
_BOSON_VIDEO_FIELDS: Final = frozenset({"ref_image", "input", "input_tts", "size"})
_UNSUPPORTED_OPENAI_FIELDS: Final = frozenset(
    {"seconds", "input_reference", "characters", "resolution", *OPENROUTER_VIDEO_FIELDS}
)


def _video_object(raw_response: httpx.Response, custom_llm_provider: str | None, model: str | None) -> VideoObject:
    fields: Final = _FIELDS.validate_python(raw_response.json())
    error: Final = fields.get("error")
    video_id: Final = fields.get("id")
    return VideoObject.model_validate(
        {
            **fields,
            "error": {"message": error} if isinstance(error, str) else error,
            "id": (
                encode_video_id_with_provider(video_id, custom_llm_provider, model)
                if custom_llm_provider and isinstance(video_id, str)
                else video_id
            ),
        }
    )


class BosonVideoConfig(OpenAIVideoConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseVideoConfig declares list
        return ["model", "size", "extra_headers", "ref_image", "input", "input_tts"]

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: get_optional_params_video_generation merges extra_body into it
        unsupported: Final = sorted(
            key
            for key, value in video_create_optional_params.items()
            if key in _UNSUPPORTED_OPENAI_FIELDS and value is not None
        )
        if unsupported and not drop_params:
            raise litellm.UnsupportedParamsError(
                status_code=400,
                message=f"Boson AI video generation does not support {', '.join(unsupported)}. "
                "Set drop_params to true to drop them.",
                model=model,
                llm_provider="boson",
            )
        return {
            key: value
            for key, value in video_create_optional_params.items()
            if key in _BOSON_VIDEO_FIELDS and value is not None
        }

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseVideoConfig contract
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseVideoConfig contract
        resolved_key: Final = boson_api_key(api_key or (litellm_params.api_key if litellm_params else None))
        if not resolved_key:
            raise litellm.AuthenticationError(
                message="Boson AI API key is required. Set BOSON_API_KEY or pass api_key.",
                llm_provider="boson",
                model=model,
            )
        return {**headers, "Authorization": f"Bearer {resolved_key}"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: BaseVideoConfig contract
    ) -> str:
        return join_api_base(boson_api_base(api_base), "videos")

    def use_multipart_form_data(self) -> bool:
        return False

    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict[str, object],  # mutable-ok: BaseVideoConfig contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],  # mutable-ok: BaseVideoConfig contract
    ) -> tuple[dict[str, object], RequestFiles, str]:  # mutable-ok: BaseVideoConfig contract
        fields: Final = {
            key: value
            for key, value in video_create_optional_request_params.items()
            if key in _BOSON_VIDEO_FIELDS and value is not None
        }
        speech_fields: Final = fields.get("input_tts")
        speech: Final = (
            {**(_FIELDS.validate_python(speech_fields) if isinstance(speech_fields, Mapping) else {}), "input": prompt}
            if prompt
            else speech_fields
        )
        return (
            {**fields, "model": model, **({"input_tts": speech} if speech is not None else {})},
            (),
            api_base,
        )

    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: BaseVideoConfig contract
    ) -> VideoObject:
        return _video_object(raw_response, custom_llm_provider, model)

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        client: "HTTPHandler | None" = None,
    ) -> VideoObject:
        return _video_object(raw_response, custom_llm_provider, None)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: signature fixed by BaseVideoConfig
    ) -> BaseLLMException:
        return BosonException(message=error_message, status_code=status_code, headers=headers)
