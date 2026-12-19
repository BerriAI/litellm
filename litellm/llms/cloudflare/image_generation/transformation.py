import base64
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Literal

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.images.fan_out import image_request_count
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.image_generation.transformation import BaseImageGenerationConfig
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.llms.cloudflare.chat.transformation import CloudflareError
from litellm.llms.cloudflare.common_utils import (
    CLOUDFLARE_MISSING_API_BASE_MESSAGE,
    unwrap_workers_ai_result,
    workers_ai_default_api_base,
    workers_ai_run_url,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, OpenAIImageGenerationOptionalParams
from litellm.types.utils import ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer


_REQUEST_ONLY_PARAMS: Final = frozenset({"n", "extra_body", "extra_headers"})
_EXTRA_BODY: Final = TypeAdapter(Mapping[str, object])
_ERROR_BODY_LIMIT: Final = 500


class _WorkersAIImageResult(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    image: str


class _WorkersAIError(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    message: str


class _WorkersAIErrorEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    errors: tuple[_WorkersAIError, ...] = ()


def _no_image_reason(raw_response: httpx.Response, error: Exception) -> str:
    try:
        errors: Final = _WorkersAIErrorEnvelope.model_validate_json(raw_response.content).errors
    except ValidationError:
        return unparseable_response_message(raw_response, error)
    return "; ".join(cloudflare_error.message for cloudflare_error in errors) or unparseable_response_message(
        raw_response, error
    )


def _size_to_dimensions(size: object) -> Mapping[str, int]:
    width, separator, height = str(size).partition("x")
    if not (separator and width.isdecimal() and height.isdecimal()):
        raise ValueError(f"Invalid size {size!r}. Cloudflare Workers AI expects '<width>x<height>', e.g. '1024x1024'.")
    return {"width": int(width), "height": int(height)}


class CloudflareImageGenerationConfig(BaseImageGenerationConfig):
    """
    https://developers.cloudflare.com/workers-ai/models/?tasks=Text-to-Image
    """

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIImageGenerationOptionalParams]:  # mutable-ok: inherited contract
        return ["n", "size"]

    def get_native_response_format(self, model: str) -> Literal["b64_json"]:
        return "b64_json"

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        size: Final = non_default_params.get("size")
        return {
            **{key: value for key, value in non_default_params.items() if key != "size"},
            **(_size_to_dimensions(size) if size is not None else {}),
            **optional_params,
        }

    def get_request_count(self, model: str, optional_params: Mapping[str, object]) -> int:
        return image_request_count(optional_params.get("n"), model=model, llm_provider="cloudflare")

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        resolved_api_base: Final = api_base or workers_ai_default_api_base()
        if resolved_api_base is None:
            raise ValueError(CLOUDFLARE_MISSING_API_BASE_MESSAGE)
        return workers_ai_run_url(resolved_api_base, model)

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: inherited contract
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        resolved_api_key: Final = api_key or get_secret_str("CLOUDFLARE_API_KEY")
        if not resolved_api_key:
            raise ValueError("Missing Cloudflare API Key - set CLOUDFLARE_API_KEY or pass api_key explicitly")
        return {**headers, "Authorization": f"Bearer {resolved_api_key}"}

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return CloudflareError(status_code=status_code, message=error_message)

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: inherited contract
        return {
            "prompt": prompt,
            **{key: value for key, value in optional_params.items() if key not in _REQUEST_ONLY_PARAMS},
            **_EXTRA_BODY.validate_python(optional_params.get("extra_body") or {}),
        }

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        return ImageResponse(data=[ImageObject(b64_json=self._b64_image(raw_response))])

    def _b64_image(self, raw_response: httpx.Response) -> str:
        if raw_response.headers.get("content-type", "").startswith("image/"):
            return base64.b64encode(raw_response.content).decode("ascii")
        try:
            return _WorkersAIImageResult.model_validate(unwrap_workers_ai_result(raw_response.json())).image
        except (ValueError, ValidationError) as e:
            raise self.get_error_class(
                error_message=f"Cloudflare Workers AI returned no image: {_no_image_reason(raw_response, e)[:_ERROR_BODY_LIMIT]}",
                status_code=raw_response.status_code if raw_response.is_error else httpx.codes.BAD_GATEWAY,
                headers=raw_response.headers,
            ) from None
