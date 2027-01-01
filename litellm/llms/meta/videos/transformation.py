"""
Muse Video on the Meta Model API. `/v1/videos` returns OpenAI's video object and follows OpenAI's
poll and download routes, but a job is created from a JSON body that names the clip length `duration`
and its shape `ratio`.

Docs: https://dev.meta.ai/docs/muse-video
"""

from types import MappingProxyType
from typing import Final

from httpx._types import RequestFiles

from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.openai.videos.transformation import OpenAIVideoConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import VideoCreateOptionalRequestParams

DEFAULT_META_API_BASE: Final = "https://api.meta.ai/v1"

_RATIO_BY_SIZE: Final = MappingProxyType(
    {
        "1280x720": "16:9",
        "720x1280": "9:16",
        "960x720": "4:3",
        "720x960": "3:4",
        "720x720": "1:1",
        "1680x720": "21:9",
    }
)
_UNSUPPORTED_PARAMS: Final = frozenset(
    {"input_reference", "characters", "frame_images", "input_references", "generate_audio", "seed", "image"}
)
_NOT_SENT: Final = frozenset({"model", "prompt", "extra_headers", "extra_body"})


def _whole_seconds(seconds: object) -> int | None:
    return int(seconds) if isinstance(seconds, str) and seconds.isdigit() else None


class MetaVideoConfig(OpenAIVideoConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseVideoConfig contract
        return ["model", "prompt", "seconds", "size", "duration", "aspect_ratio", "resolution", "user", "extra_headers"]

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseVideoConfig contract; extra_body merge mutates this dict
        params: Final = {key: value for key, value in video_create_optional_params.items() if value is not None}
        size: Final = params.get("size")
        seconds: Final = params.get("seconds")
        rejected: Final = tuple(
            name
            for name, is_rejected in (
                *((key, True) for key in params if key in _UNSUPPORTED_PARAMS),
                ("size", size is not None and size not in _RATIO_BY_SIZE),
                ("seconds", seconds is not None and _whole_seconds(seconds) is None),
            )
            if is_rejected
        )
        if rejected and not drop_params:
            raise UnsupportedParamsError(
                message=(
                    f"meta video generation does not support {', '.join(rejected)}"
                    f" (size is one of {', '.join(_RATIO_BY_SIZE)} and seconds is a whole number),"
                    " set drop_params=True to ignore them"
                ),
                model=model,
                llm_provider="meta",
            )
        mapped: Final = (
            ("duration", params.get("duration", _whole_seconds(seconds))),
            ("ratio", params.get("aspect_ratio", _RATIO_BY_SIZE.get(size) if isinstance(size, str) else None)),
            ("resolution", params.get("resolution")),
            ("safety_identifier", params.get("user")),
        )
        return {key: value for key, value in mapped if value is not None}

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseVideoConfig contract
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseVideoConfig contract
        resolved_key: Final = (
            api_key
            or (litellm_params.api_key if litellm_params is not None else None)
            or get_secret_str("META_API_KEY")
        )
        if resolved_key is None:
            raise ValueError("Meta API key not set. Pass api_key or set the META_API_KEY environment variable")
        return {**headers, "Authorization": f"Bearer {resolved_key}"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: BaseVideoConfig contract
    ) -> str:
        return join_api_base(api_base or get_secret_str("META_API_BASE") or DEFAULT_META_API_BASE, "videos")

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
        return (
            {
                "model": model,
                "prompt": prompt,
                **{
                    key: value
                    for key, value in video_create_optional_request_params.items()
                    if key not in _NOT_SENT and value is not None
                },
            },
            (),
            api_base,
        )
