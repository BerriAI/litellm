from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.cohere.rerank.transformation import CohereRerankConfig
from litellm.llms.openrouter.common_utils import OpenRouterModelInfo


class OpenRouterRerankConfig(CohereRerankConfig):
    """OpenRouter's /api/v1/rerank uses the Cohere wire format with a different host and credential."""

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        return ensure_api_route(OpenRouterModelInfo.get_api_base(api_base), "rerank")

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: matches CohereRerankConfig's override contract
        resolved_api_key: Final = OpenRouterModelInfo.get_api_key(api_key)
        if resolved_api_key is None:
            raise ValueError("OpenRouter API key is required. Set OPENROUTER_API_KEY or pass api_key.")
        default_headers: Final[Mapping[str, object]] = {
            "Authorization": f"Bearer {resolved_api_key}",
            "accept": "application/json",
            "content-type": "application/json",
        }
        return {**default_headers, **headers}
