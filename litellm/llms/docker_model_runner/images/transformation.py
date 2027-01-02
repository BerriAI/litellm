"""
Docker Model Runner Image Generation API Configuration.

Docker Model Runner provides image generation via the Diffusers backend:
/engines/diffusers/v1/images/generations

Docs: https://docs.docker.com/ai/model-runner/api-reference/
"""

from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIImageGenerationOptionalParams,
)
from litellm.types.utils import ImageObject, ImageResponse

_RESPONSE_OBJECT: Final = TypeAdapter(dict[str, object])
_RESPONSE_ITEMS: Final = TypeAdapter(list[dict[str, object]])


class DockerModelRunnerImageGenerationConfig(BaseImageGenerationConfig):
    DEFAULT_BASE_URL: str = "http://localhost:12434"

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIImageGenerationOptionalParams]:  # mutable-ok: signature dictated by BaseImageGenerationConfig
        return [
            "n",
            "size",
            "response_format",
        ]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        optional_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        supported_params: Final = self.get_supported_openai_params(model)
        mapped: Final = {k: v for k, v in non_default_params.items() if k in supported_params}
        return {**optional_params, **mapped}

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        litellm_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        stream: bool | None = None,
    ) -> str:
        base_url: Final = (
            (api_base or get_secret_str("DOCKER_MODEL_RUNNER_API_BASE") or self.DEFAULT_BASE_URL)
            .rstrip("/")
            .removesuffix("/engines/v1")
        )
        if base_url.endswith("/images/generations"):
            return base_url
        return f"{base_url}/engines/diffusers/v1/images/generations"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        optional_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        litellm_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        default_headers: Final[dict[str, object]] = {  # mutable-ok: API request headers
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'dummy-key'}",
        }
        return {**default_headers, **headers}

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        litellm_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        headers: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        return {
            "model": model,
            "prompt": prompt,
            **optional_params,
        }

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        optional_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        litellm_params: dict[str, object],  # mutable-ok: signature dictated by BaseImageGenerationConfig
        encoding: object,
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        try:
            response_data: Final = _RESPONSE_OBJECT.validate_python(raw_response.json())
        except Exception as e:
            raise ValueError(
                f"Error parsing response: {raw_response.text}, status_code={raw_response.status_code}"
            ) from e

        if not model_response.data:
            model_response.data = []  # rebind-ok: fills the caller's response object in place, the transform contract

        data_list: Final = _RESPONSE_ITEMS.validate_python(response_data.get("data", []))
        for item in data_list:
            if isinstance(b64_json := item.get("b64_json"), str) and b64_json:
                model_response.data.append(
                    ImageObject(
                        b64_json=b64_json,
                        url=None,
                        revised_prompt=None,
                    )
                )

        return model_response
