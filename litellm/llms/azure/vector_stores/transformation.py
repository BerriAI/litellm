import re
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx

from litellm.llms.azure.common_utils import BaseAzureLLM, is_azure_openai_v1_base
from litellm.llms.openai.vector_stores.transformation import OpenAIVectorStoreConfig
from litellm.types.router import GenericLiteLLMParams

_FOUNDRY_PROJECT_V1_VECTOR_STORES_PATH: Final = re.compile(r"/api/projects/[^/]+/openai/v1/vector_stores$")


def _rejected_by_azure(url: httpx.URL, opts_out: bool) -> bool:
    api_versions: Final = url.params.get_list("api-version")
    if not api_versions:
        return False
    if opts_out or _FOUNDRY_PROJECT_V1_VECTOR_STORES_PATH.search(url.path) is not None:
        return True
    return url.path.endswith("/openai/v1/vector_stores") and not BaseAzureLLM.is_azure_v1_api_version(api_versions[0])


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
        v1_route: Final = is_azure_openai_v1_base(resolved_api_base) or opts_out
        complete_url: Final = BaseAzureLLM.get_base_azure_url(
            api_base=resolved_api_base if v1_route else api_base,
            litellm_params=litellm_params,
            route="/openai/v1/vector_stores" if v1_route else "/openai/vector_stores",
        )
        parsed_url: Final = httpx.URL(complete_url)
        if not _rejected_by_azure(parsed_url, opts_out):
            return complete_url
        return str(parsed_url.copy_with(params=parsed_url.params.remove("api-version")))

    def get_vector_store_url(self, api_base: str, encoded_vector_store_id: str) -> str:
        path, _, query = api_base.partition("?")
        url: Final = f"{path}/{encoded_vector_store_id}"
        return f"{url}?{query}" if query else url

    def validate_environment(
        self, headers: dict[str, object], litellm_params: GenericLiteLLMParams | None
    ) -> dict[str, object]:
        return BaseAzureLLM.base_validate_azure_environment(headers=headers, litellm_params=litellm_params)
