from collections.abc import Mapping
from typing import Final

import httpx

from litellm.llms.azure.common_utils import BaseAzureLLM, is_azure_openai_v1_base
from litellm.llms.openai.vector_stores.transformation import OpenAIVectorStoreConfig
from litellm.types.router import GenericLiteLLMParams


class AzureOpenAIVectorStoreConfig(OpenAIVectorStoreConfig):
    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: Mapping[str, object],
    ) -> str:
        configured_api_version: Final = litellm_params.get("api_version")
        api_version: Final = configured_api_version if isinstance(configured_api_version, str) else None
        resolved_api_base: Final = BaseAzureLLM.resolve_azure_api_base(api_base)
        opts_out: Final = BaseAzureLLM.is_api_version_opt_out(api_version)
        if not (is_azure_openai_v1_base(resolved_api_base) or opts_out):
            return BaseAzureLLM.get_base_azure_url(
                api_base=api_base,
                litellm_params=litellm_params,
                route="/openai/vector_stores",
            )
        v1_url: Final = httpx.URL(
            BaseAzureLLM.get_base_azure_url(
                api_base=resolved_api_base,
                litellm_params=litellm_params,
                route="/openai/v1/vector_stores",
            )
        )
        if opts_out or BaseAzureLLM.is_foundry_project_v1_base(resolved_api_base):
            return str(v1_url.copy_with(params=v1_url.params.remove("api-version")))
        return str(v1_url)

    def get_vector_store_url(self, api_base: str, encoded_vector_store_id: str) -> str:
        path, _, query = api_base.partition("?")
        url: Final = f"{path}/{encoded_vector_store_id}"
        return f"{url}?{query}" if query else url

    def validate_environment(
        self, headers: dict[str, object], litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, object]:
        return BaseAzureLLM.base_validate_azure_environment(headers=headers, litellm_params=litellm_params)
