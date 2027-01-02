from collections.abc import Mapping
from typing import Final

import httpx2 as httpx

import litellm
from litellm.llms.azure_ai.common_utils import (
    AzureFoundryModelInfo,
    get_azure_ai_auth_headers,
)
from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig
from litellm.secret_managers.main import get_secret_str
from litellm.utils import add_path_to_api_base


class AzureFoundryFluxImageEditConfig(OpenAIImageEditConfig):
    """
    Azure AI Foundry FLUX image edit config

    Supports FLUX models including FLUX-1-kontext-pro for image editing.

    Azure AI Foundry FLUX models handle image editing through the /images/edits endpoint,
    same as standard Azure OpenAI models. The request format uses multipart/form-data
    with image files and prompt.
    """

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseImageEditConfig contract
        return [param for param in super().get_supported_openai_params(model) if param != "markup"]

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        """
        Validate Azure AI Foundry environment and set up authentication
        Uses the Api-Key header format, or an Entra ID / OAuth bearer token when no key is set
        """
        headers.update(
            get_azure_ai_auth_headers(
                api_key=AzureFoundryModelInfo.get_api_key(api_key, litellm_params=litellm_params),
                litellm_params=litellm_params,
                api_key_header="Api-Key",
            )
        )
        return headers

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Constructs a complete URL for Azure AI Foundry image edits API request.

        Azure AI Foundry FLUX models handle image editing through the /images/edits
        endpoint.

        Args:
        - model: Model name (deployment name for Azure AI Foundry)
        - api_base: Base URL for Azure AI endpoint
        - litellm_params: Additional parameters including api_version

        Returns:
        - Complete URL for the image edits endpoint
        """
        api_base = AzureFoundryModelInfo.get_api_base(api_base)

        if api_base is None:
            raise ValueError(
                "Azure AI API base is required. Set AZURE_AI_API_BASE environment variable or pass api_base parameter."
            )

        api_version = litellm_params.get("api_version") or litellm.api_version or get_secret_str("AZURE_AI_API_VERSION")
        if api_version is None:
            # API version is mandatory for Azure AI Foundry
            raise ValueError(
                "Azure API version is required. Set AZURE_AI_API_VERSION environment variable or pass api_version parameter."
            )

        # Add the path to the base URL using the model as deployment name
        # Azure AI Foundry FLUX models use /images/edits for editing
        if "/openai/deployments/" in api_base:
            new_url = add_path_to_api_base(
                api_base=api_base,
                ending_path="/images/edits",
            )
        else:
            new_url = add_path_to_api_base(
                api_base=api_base,
                ending_path=f"/openai/deployments/{model}/images/edits",
            )

        # Use the new query_params dictionary
        final_url: Final = httpx.URL(new_url).copy_with(params={"api-version": api_version})

        return str(final_url)
