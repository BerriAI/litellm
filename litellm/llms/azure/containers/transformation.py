from collections.abc import Mapping
from typing import Final
from urllib.parse import parse_qs, urlparse, urlunparse

from litellm.llms.azure.common_utils import BaseAzureLLM
from litellm.llms.openai.containers.transformation import OpenAIContainerConfig
from litellm.types.generic_litellm_params import GenericLiteLLMParams

# Endpoint-specific path suffixes that may appear in a deployment's api_base
# (e.g. the responses endpoint URL is stored as api_base for Azure models).
# Strip these before building the containers URL so we always start from the
# resource root (https://resource.cognitiveservices.azure.com).
_AZURE_ENDPOINT_PATHS: Final = ("/openai/responses",)


class AzureContainerConfig(OpenAIContainerConfig):
    """
    Configuration class for Azure OpenAI container API.

    Inherits request/response transformations from OpenAIContainerConfig since
    Azure's container API is wire-compatible with OpenAI's. Only overrides
    authentication (api-key header) and URL construction (openai/v1/containers path).

    Azure container API reference:
    https://learn.microsoft.com/en-us/azure/foundry/openai/latest#containers
    """

    def validate_environment(
        self,
        headers: dict[str, str],
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> dict[str, str]:
        return BaseAzureLLM.base_validate_azure_environment(
            headers=headers,
            litellm_params=GenericLiteLLMParams(api_key=api_key),
        )

    @staticmethod
    def _normalize_api_base(api_base: str | None) -> str | None:
        """Strip endpoint-specific path suffixes from api_base to get the resource root."""
        if not api_base:
            return api_base
        parsed: Final = urlparse(api_base)
        path: Final = parsed.path.rstrip("/")
        for ep in _AZURE_ENDPOINT_PATHS:
            if path.endswith(ep):
                return urlunparse((parsed.scheme, parsed.netloc, path[: -len(ep)], "", "", ""))
        return api_base

    @staticmethod
    def _extract_api_version(api_base: str | None) -> str | None:
        """Return the api-version query param from api_base if present."""
        if not api_base:
            return None
        return parse_qs(urlparse(api_base).query).get("api-version", [None])[0]

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Build the Azure container endpoint URL.

        Azure container API uses the path:
          {endpoint}/openai/v1/containers
        when api_version is 'v1', 'latest', or 'preview'; otherwise:
          {endpoint}/openai/containers

        The deployment's api_base may be the responses endpoint URL
        (e.g. .../openai/responses?api-version=2025-04-01-preview). We
        prefer the api-version embedded there over the deployment's
        api_version field, which may point to an older chat API version.
        """
        effective_params: Final = dict(litellm_params)
        api_version_from_base: Final = self._extract_api_version(api_base)
        if api_version_from_base:
            effective_params["api_version"] = api_version_from_base
        return BaseAzureLLM.get_base_azure_url(
            api_base=self._normalize_api_base(api_base),
            litellm_params=effective_params,
            route="/openai/containers",
            default_api_version="v1",
        )
