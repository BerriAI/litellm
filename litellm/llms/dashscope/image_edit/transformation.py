import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx
from httpx._types import RequestFiles
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict, override

import litellm
from litellm.images.utils import image_to_data_url
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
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
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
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


class _ImageReference(TypedDict):
    image_url: ReadOnly[str]


_IMAGES: Final = TypeAdapter(tuple[object, ...])
_IMAGE_REFERENCE: Final = TypeAdapter(_ImageReference)
_LOADABLE_URL: Final = re.compile(r"(?:https?|oss)://(?=[^/?#\s])|data:[^,]*;base64,", re.IGNORECASE)


def _entries(references: object) -> tuple[object, ...] | None:
    try:
        return _IMAGES.validate_json(references) if isinstance(references, str) else _IMAGES.validate_python(references)
    except ValidationError:
        return None


def _loadable_url(entry: object) -> str | None:
    try:
        url: Final = _IMAGE_REFERENCE.validate_python(entry)["image_url"]
    except ValidationError:
        return None
    match: Final = _LOADABLE_URL.match(url)
    return None if match is None else match.group().lower() + url[match.end() :]


def _reference_urls(references: object) -> tuple[str | None, ...]:
    if references is None:
        return ()
    entries: Final = _entries(references)
    return (None,) if entries is None else tuple(map(_loadable_url, entries))


def _sendable_reference_urls(references: object, uploads: int, model: str, drop_params: bool) -> tuple[str, ...]:
    urls: Final = _reference_urls(references)
    if None in urls and not drop_params:
        raise litellm.UnsupportedParamsError(
            message=(
                "DashScope image edit takes `images` as a list of objects that each carry an `image_url` DashScope "
                "can load, an http(s) URL, an oss:// URL, or a base64 data URL, so a `file_id` reference or bare base64 "
                "cannot be sent. To drop the references DashScope cannot load, set `litellm.drop_params = True`."
            ),
            model=model,
            llm_provider="dashscope",
        )
    loadable: Final = tuple(url for url in urls if url is not None)
    return loadable[: max(MAX_INPUT_IMAGES - uploads, 0)] if drop_params else loadable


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
            key: _dashscope_size(value) if key == "size" else value
            for key, value in image_edit_optional_params.items()
            if key in DASHSCOPE_IMAGE_EDIT_PARAMS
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
        uploads: Final = tuple(candidate for candidate in candidates if candidate is not None)
        images: Final = (
            *uploads,
            *_sendable_reference_urls(
                image_edit_optional_request_params.get(JSON_IMAGES_PARAM),
                len(uploads),
                model,
                drops_unsupported_params(litellm_params.drop_params),
            ),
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
