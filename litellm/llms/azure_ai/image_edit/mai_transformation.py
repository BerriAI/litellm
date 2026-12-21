from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import httpx
from httpx._types import RequestFiles

from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import json_contains, require_get, set_item
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import decoded_json
from litellm.llms.azure_ai.common_utils import (
    AzureFoundryModelInfo,
    get_azure_ai_auth_headers,
)
from litellm.llms.azure_ai.image_generation.mai_transformation import (
    AzureFoundryMAIImageGenerationConfig,
)
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.llms.openai.common_utils import OpenAIError
from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.llms.openai import FileTypes
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ImageResponse
from litellm.utils import convert_to_model_response_object

if TYPE_CHECKING:
    from litellm.litellm_core_utils.logging import Logging as LiteLLMLoggingObj


class AzureFoundryMAIImageEditConfig(OpenAIImageEditConfig):
    """Azure AI Foundry MAI image editing (e.g. MAI-Image-2.5)."""

    def get_supported_openai_params(self, model: str) -> list[str]:
        return ["prompt", "image", "model", "n"]

    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: must match the return type of BaseImageEditConfig.map_openai_params
        max_images: Final = AzureFoundryMAIImageGenerationConfig.MAX_IMAGES_PER_REQUEST
        n: Final = image_edit_optional_params.get("n")
        if n is not None and str(n).strip() != str(max_images) and not drop_params:
            raise UnsupportedParamsError(
                message=(
                    f"n={n} is not supported for model {model}. The Azure AI MAI image edit endpoint returns "
                    f"exactly {max_images} image per request and rejects a count field. Send one request per "
                    "image, or set drop_params=True to drop n."
                ),
                llm_provider="azure_ai",
                model=model,
            )
        return {key: value for key, value in image_edit_optional_params.items() if key != "n"}

    def uses_json_body(
        self,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
    ) -> bool:
        return False

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        headers.update(
            get_azure_ai_auth_headers(
                api_key=AzureFoundryModelInfo.get_api_key(api_key, litellm_params=litellm_params),
                litellm_params=litellm_params,
                api_key_header="api-key",
            )
        )
        return headers

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict,
    ) -> str:
        api_base = AzureFoundryModelInfo.get_api_base(api_base)

        if api_base is None:
            raise ValueError(
                "Azure AI API base is required. Set AZURE_AI_API_BASE environment variable or pass api_base parameter."
            )

        api_version: Final = litellm_params.get("api_version") or get_secret_str("AZURE_AI_API_VERSION") or "preview"

        return AzureFoundryMAIImageGenerationConfig.get_mai_image_edit_url(
            api_base=api_base,
            api_version=api_version,
        )

    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        request_params: Final[dict[str, object]] = {
            "model": model,
            **image_edit_optional_request_params,
        }
        if prompt is not None:
            request_params["prompt"] = prompt

        data_without_files = {key: value for key, value in request_params.items() if key not in ["image", "mask"]}
        files_list: Final[list[tuple[str, Any]]] = []

        if image is not None:
            image_list: Final = [image] if not isinstance(image, list) else image
            for _image in image_list:
                if _image is not None:
                    self._add_image_to_files(
                        files_list=files_list,
                        image=_image,
                        field_name="image",
                    )
                    break

        return data_without_files, files_list

    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: "LiteLLMLoggingObj",
    ) -> ImageResponse:
        try:
            response: Final = decoded_json(raw_response)
        except Exception as e:
            raise OpenAIError(
                message=unparseable_response_message(raw_response, e), status_code=raw_response.status_code
            ) from None

        if json_contains(response, "usage"):
            set_item(
                response,
                "usage",
                AzureFoundryMAIImageGenerationConfig.normalize_mai_image_usage(require_get(response).get("usage")),
            )

        logging_obj.post_call(
            input="",
            api_key="",
            additional_args={"complete_input_dict": {}},
            original_response=response,
        )

        return convert_to_model_response_object(
            response_object=response,
            model_response_object=ImageResponse(),
            response_type="image_generation",
        )
