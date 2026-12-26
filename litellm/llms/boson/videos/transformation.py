from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, TypeAlias

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.cost.video.pricing import video_output_cost_per_second
from litellm.litellm_core_utils.model_cost_table import published
from litellm.litellm_core_utils.mp4_duration import mp4_duration_seconds
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.videos.async_task_utils import OPENROUTER_VIDEO_FIELDS
from litellm.llms.custom_httpx.http_handler import HTTPHandler, get_async_httpx_client
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider

from ..common_utils import BosonException, boson_api_base, boson_api_key, boson_billed_characters

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
else:
    LiteLLMLoggingObj: TypeAlias = object
    AsyncHTTPHandler: TypeAlias = object

_FIELDS: Final = TypeAdapter(dict[str, object])
_BOSON_VIDEO_FIELDS: Final = frozenset({"ref_image", "avatar_id", "tier", "orientation", "input", "input_tts", "size"})
_AVATAR_MODEL: Final = "higgs-avatar"
_DEFAULT_SPEECH_MODEL: Final = "higgs-tts-3.1"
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


def _content_request(raw_response: httpx.Response) -> tuple[str, dict[str, str]]:  # mutable-ok: http_handler wants dict
    sent: Final = raw_response.request
    return f"{str(sent.url).rstrip('/')}/content", {"Authorization": sent.headers["authorization"]}


def _rates(model: str) -> Mapping[str, object]:
    return _FIELDS.validate_python(published().get(f"boson/{model}") or {})


def _with_cost(video: VideoObject, cost: float) -> VideoObject:
    priced: Final = video.model_copy()
    priced.hidden_params = {**video.hidden_params, "response_cost": cost}
    return priced


def _with_length(video: VideoObject, seconds: float | None) -> VideoObject:
    if seconds is None:
        verbose_logger.warning("Boson AI returned a finished video without a readable length, so it logs no cost")
        return video
    return _with_cost(
        video.model_copy(
            update={
                "seconds": str(seconds),
                "usage": {"duration_seconds": seconds, "video_resolution": video.size},
            }
        ),
        (video_output_cost_per_second(_rates(_AVATAR_MODEL), video.size) or 0.0) * seconds,
    )


def _speech_cost(request_data: Mapping[str, object] | None) -> float:
    sent: Final = (request_data or {}).get("input_tts")
    speech: Final = _FIELDS.validate_python(sent) if isinstance(sent, Mapping) else {}
    text: Final = speech.get("input")
    rate: Final = _rates(str(speech.get("model") or _DEFAULT_SPEECH_MODEL)).get("input_cost_per_character")
    if not isinstance(text, str) or not isinstance(rate, (int, float)):
        return 0.0
    return boson_billed_characters(text) * rate


def _read_seconds(content: httpx.Response) -> float | None:
    head = b""  # rebind-ok: grows until it holds the whole movie header
    try:
        for chunk in content.iter_bytes():
            head += chunk
            if (seconds := mp4_duration_seconds(head)) is not None:
                return seconds
        return None
    finally:
        content.close()


async def _aread_seconds(content: httpx.Response) -> float | None:
    head = b""  # rebind-ok: grows until it holds the whole movie header
    try:
        async for chunk in content.aiter_bytes():
            head += chunk
            if (seconds := mp4_duration_seconds(head)) is not None:
                return seconds
        return None
    finally:
        await content.aclose()


class BosonVideoConfig(OpenAIVideoConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseVideoConfig declares list
        return ["model", "extra_headers", *sorted(_BOSON_VIDEO_FIELDS)]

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
            {
                "model": _DEFAULT_SPEECH_MODEL,
                **(_FIELDS.validate_python(speech_fields) if isinstance(speech_fields, Mapping) else {}),
                "input": prompt,
            }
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
        video: Final = _video_object(raw_response, custom_llm_provider, model)
        speech_cost: Final = _speech_cost(request_data)
        return _with_cost(video, speech_cost) if speech_cost else video

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        client: "HTTPHandler | None" = None,
    ) -> VideoObject:
        video: Final = _video_object(raw_response, custom_llm_provider, None)
        if video.status != "completed":
            return video
        url, headers = _content_request(raw_response)
        http: Final = client or HTTPHandler()
        return _with_length(video, _read_seconds(http.get(url=url, headers=headers, stream=True)))

    async def async_transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        client: "AsyncHTTPHandler | None" = None,
    ) -> VideoObject:
        video: Final = _video_object(raw_response, custom_llm_provider, None)
        if video.status != "completed":
            return video
        url, headers = _content_request(raw_response)
        http: Final = client or get_async_httpx_client(llm_provider=LlmProviders.BOSON)
        return _with_length(video, await _aread_seconds(await http.get(url=url, headers=headers, stream=True)))

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: signature fixed by BaseVideoConfig
    ) -> BaseLLMException:
        return BosonException(message=error_message, status_code=status_code, headers=headers)
