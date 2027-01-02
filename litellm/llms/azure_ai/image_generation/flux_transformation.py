from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.exceptions import (
    BadRequestError,
    ContentPolicyViolationError,
    UnsupportedParamsError,
    error_response_without_credentials,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.openai.image_generation import GPTImageGenerationConfig
from litellm.types.llms.openai import OpenAIImageGenerationOptionalParams

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])

FLUX2_DROPPED_OPENAI_PARAMS: Final[tuple[OpenAIImageGenerationOptionalParams, ...]] = (
    "background",
    "moderation",
    "output_compression",
    "quality",
    "user",
)


class AzureFoundryFluxImageGenerationConfig(GPTImageGenerationConfig):
    """Azure Foundry BFL API configuration for FLUX image generation."""

    @staticmethod
    def get_flux2_image_generation_url(
        api_base: str | None,
        model: str,
        api_version: str | None,
    ) -> str:
        """
        Constructs the complete URL for Azure AI FLUX 2 image generation.

        FLUX 2 models on Azure AI use a different URL pattern than standard Azure OpenAI:
        - Standard: /openai/deployments/{model}/images/generations
        - FLUX 2: /providers/blackforestlabs/v1/{model-path}

        Args:
            api_base: Base URL (e.g., https://litellm-ci-cd-prod.services.ai.azure.com)
            model: Model name (e.g., FLUX.2-flex or FLUX.2-pro)
            api_version: API version (e.g., preview)

        Returns:
            Complete URL for the FLUX 2 image generation endpoint
        """
        if api_base is None:
            raise ValueError("api_base is required for Azure AI FLUX 2 image generation")

        api_base = api_base.rstrip("/")
        api_version = api_version or "preview"

        # If the api_base already contains /providers/, it's already a complete path
        if "/providers/" in api_base:
            if "?" in api_base:
                return api_base
            return f"{api_base}?api-version={api_version}"

        provider_model_path: Final = AzureFoundryFluxImageGenerationConfig.get_flux2_provider_model_path(model)
        flux_route: Final = f"providers/blackforestlabs/v1/{provider_model_path}"
        return f"{join_api_base(api_base, flux_route)}?api-version={api_version}"

    @staticmethod
    def is_flux2_model(model: str) -> bool:
        """
        Check if the model is an Azure AI FLUX 2 model.

        Args:
            model: Model name (e.g., flux.2-pro, azure_ai/flux.2-pro)

        Returns:
            True if the model is a FLUX 2 model
        """
        model_lower: Final = model.lower().replace(".", "-").replace("_", "-")
        return "flux-2" in model_lower or "flux2" in model_lower

    @staticmethod
    def raise_if_flux2_refused(model: str | None, raw_response: httpx.Response) -> None:
        if model is None or not AzureFoundryFluxImageGenerationConfig.is_flux2_model(model):
            return
        if b"refusal" not in raw_response.content:
            return
        try:
            body: Final = _JSON_OBJECT.validate_json(raw_response.content)
        except ValueError:
            return
        if body.get("stop_reason") != "refusal":
            return
        raise ContentPolicyViolationError(
            message=f"Azure AI refused to generate the image (stop_reason=refusal). Response: {raw_response.text}",
            model=model,
            llm_provider="azure_ai",
            response=error_response_without_credentials(400, raw_response, "https://ai.azure.com/"),
        )

    @staticmethod
    def get_flux2_provider_model_path(model: str) -> str:
        normalized_model: Final = model.lower().replace(".", "-").replace("_", "-")
        return "flux-2-flex" if "flux-2-flex" in normalized_model else "flux-2-pro"

    def get_native_response_format(self, model: str) -> Literal["b64_json"] | None:
        return None if self.is_flux2_model(model) else "b64_json"

    def get_supported_openai_params(self, model: str) -> list[OpenAIImageGenerationOptionalParams]:
        if not self.is_flux2_model(model):
            return super().get_supported_openai_params(model)
        return [
            "n",
            "size",
            "output_format",
            "seed",
            "safety_tolerance",
            "aspect_ratio",
            "width",
            "height",
            "num_images",
            "guidance",
            "steps",
            *FLUX2_DROPPED_OPENAI_PARAMS,
        ]

    @staticmethod
    def _map_parameter(name: str, value: object, model: str) -> tuple[tuple[str, object], ...]:
        if name in FLUX2_DROPPED_OPENAI_PARAMS:
            return ()
        if isinstance(value, str):
            if name in ("n", "num_images", "width", "height", "steps", "seed", "safety_tolerance"):
                return (("num_images" if name == "n" else name, int(value)),)
            if name == "guidance":
                return ((name, float(value)),)
        if name == "n":
            return (("num_images", value),)
        if name != "size":
            return ((name, value),)
        if str(value).lower() == "auto":
            return ()

        try:
            width, height = (int(dimension) for dimension in str(value).lower().split("x"))
        except (TypeError, ValueError):
            raise BadRequestError(
                message=f"Invalid size format '{value}'. Expected 'WxH', for example '1024x1024'.",
                model=model,
                llm_provider="azure_ai",
            )
        return (("width", width), ("height", height))

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: inherited config contract returns a dict
        if not self.is_flux2_model(model):
            return super().map_openai_params(
                non_default_params=dict(non_default_params),
                optional_params=dict(optional_params),
                model=model,
                drop_params=drop_params,
            )
        supported_params: Final = self.get_supported_openai_params(model)
        unsupported_params: Final = tuple(name for name in non_default_params if name not in supported_params)
        if unsupported_params and not drop_params:
            raise UnsupportedParamsError(
                message=(
                    f"Parameters {unsupported_params} are not supported for model {model}. "
                    f"Supported parameters are {supported_params}. Set drop_params=True to drop unsupported parameters."
                ),
                model=model,
                llm_provider="azure_ai",
            )

        mapped_params: Final[Mapping[str, object]] = MappingProxyType(
            {
                mapped_name: mapped_value
                for name, value in non_default_params.items()
                if name in supported_params
                for mapped_name, mapped_value in self._map_parameter(name, value, model)
            }
        )
        return {**optional_params, **mapped_params}
