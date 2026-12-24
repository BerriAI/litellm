from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter
from typing_extensions import override

import litellm
from litellm.images.utils import image_to_data_url
from litellm.llms.base_llm.image_edit.transformation import BaseImageEditConfig
from litellm.llms.dashscope.common_utils import (
    DASHSCOPE_CHAT_COMPATIBLE_PATH,
    DASHSCOPE_MULTIMODAL_GENERATION_PATH,
    dashscope_api_root,
    is_dashscope_native_endpoint_url,
    resolve_dashscope_endpoints,
)
from litellm.llms.dashscope.image_generation.transformation import (
    DEFAULT_API_BASE,
    OPENAI_TO_DASHSCOPE_SIZE,
    DashScopeImageGenerationConfig,
)
from litellm.llms.gemini.image_edit_references import image_reference_urls
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams, UnsupportedImageParam
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

MAX_INPUT_IMAGES: Final = 3
JSON_IMAGES_PARAM: Final = "images"
DASHSCOPE_IMAGE_EDIT_PARAMS: Final = (
    "n",
    "size",
    "negative_prompt",
    "prompt_extend",
    "watermark",
    "seed",
    JSON_IMAGES_PARAM,
)


_IMAGES: Final = TypeAdapter(tuple[object, ...])


def _referenced_image_urls(params: Mapping[str, object], model: str) -> tuple[str, ...]:
    urls: Final = image_reference_urls(params, drop_params=False)
    if not isinstance(urls, UnsupportedImageParam):
        return urls
    raise litellm.UnsupportedParamsError(
        message=(
            "DashScope image edit takes `images` as a list of objects that each carry an `image_url` string, "
            "either an http(s) URL or a base64 image data URL. A `file_id` reference cannot be sent to DashScope. "
            "To drop the references DashScope cannot load, set `litellm.drop_params = True`."
        ),
        model=model,
        llm_provider="dashscope",
    )


def _requested_images(references: object, drop_params: bool) -> Mapping[str, object]:
    requested: Final[Mapping[str, object]] = {} if references is None else {JSON_IMAGES_PARAM: references}
    if not drop_params or not isinstance(image_reference_urls(requested, drop_params=False), UnsupportedImageParam):
        return requested
    kept: Final = image_reference_urls(requested, drop_params=True)
    sendable: Final = () if isinstance(kept, UnsupportedImageParam) else kept
    return {JSON_IMAGES_PARAM: tuple({"image_url": url} for url in sendable)} if sendable else {}


def _dashscope_size(size: object) -> object:
    if not isinstance(size, str):
        return size
    return OPENAI_TO_DASHSCOPE_SIZE.get(size, size.replace("x", "*"))


def _deployment_edit_url(api_base: str) -> str:
    derives_from_root: Final = not is_dashscope_native_endpoint_url(api_base) and (
        resolve_dashscope_endpoints(api_base) is not None
        or api_base.rstrip("/").endswith(DASHSCOPE_CHAT_COMPATIBLE_PATH)
    )
    return f"{dashscope_api_root(api_base)}{DASHSCOPE_MULTIMODAL_GENERATION_PATH}" if derives_from_root else api_base


class DashScopeImageEditConfig(BaseImageEditConfig):
    def __init__(self, generation_config: DashScopeImageGenerationConfig | None = None) -> None:
        super().__init__()
        self._generation_config: Final = generation_config or DashScopeImageGenerationConfig()

    @override
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: mirrors override contract
        return list(DASHSCOPE_IMAGE_EDIT_PARAMS)

    @override
    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return {
            **{
                key: _dashscope_size(value) if key == "size" else value
                for key, value in image_edit_optional_params.items()
                if key in DASHSCOPE_IMAGE_EDIT_PARAMS and key != JSON_IMAGES_PARAM
            },
            **_requested_images(image_edit_optional_params.get(JSON_IMAGES_PARAM), drop_params),
        }

    @override
    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: mirrors override contract
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,  # mutable-ok: mirrors override contract
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return self._generation_config.validate_environment(
            headers=dict(headers),
            model=model,
            messages=[],
            optional_params={},
            litellm_params=dict(litellm_params or {}),
            api_key=api_key,
            api_base=api_base,
        )

    def _image_api_base_env(self) -> str | None:
        return get_secret_str("DASHSCOPE_API_BASE_IMAGE")

    def _default_image_api_base(self) -> str:
        return DEFAULT_API_BASE

    def _configured_chat_api_base(self) -> str | None:
        return get_secret_str("DASHSCOPE_API_BASE")

    @override
    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: mirrors override contract
    ) -> str:
        if api_base is not None:
            return _deployment_edit_url(api_base)
        env_api_base: Final = self._configured_chat_api_base()
        derived: Final = (
            f"{dashscope_api_root(env_api_base)}{DASHSCOPE_MULTIMODAL_GENERATION_PATH}" if env_api_base else None
        )
        return self._image_api_base_env() or derived or self._default_image_api_base()

    @override
    def use_multipart_form_data(self) -> bool:
        return False

    @override
    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: object,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, str],
    ) -> tuple[dict[str, object], RequestFiles]:  # mutable-ok: mirrors override contract
        candidates: Final = _IMAGES.validate_python(image) if isinstance(image, list) else (image,)
        images: Final = (
            *(candidate for candidate in candidates if candidate is not None),
            *_referenced_image_urls(image_edit_optional_request_params, model),
        )
        if len(images) > MAX_INPUT_IMAGES:
            raise litellm.BadRequestError(
                message=f"DashScope image edit accepts at most {MAX_INPUT_IMAGES} input images, got {len(images)}",
                model=model,
                llm_provider="dashscope",
            )
        prompt_content: Final = ({"text": prompt},) if prompt is not None else ()
        return {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [*({"image": image_to_data_url(item)} for item in images), *prompt_content],
                    }
                ]
            },
            "parameters": {
                key: value for key, value in image_edit_optional_request_params.items() if key != JSON_IMAGES_PARAM
            },
        }, ()

    @override
    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ImageResponse:
        return self._generation_config.transform_image_generation_response(
            model=model,
            raw_response=raw_response,
            model_response=ImageResponse(),
            logging_obj=logging_obj,
            request_data={},
            optional_params={},
            litellm_params={},
            encoding=None,
        )
