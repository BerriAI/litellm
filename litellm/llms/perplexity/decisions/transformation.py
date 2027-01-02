from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig

_PERPLEXITY_ATTRIBUTION_HEADERS: Final[Mapping[str, str]] = MappingProxyType({"X-Pplx-Integration": "litellm"})


class PerplexityDecisionsConfig(BaseDecisionsConfig):
    path = "/v1/decisions"
    api_key_env = ("PERPLEXITYAI_API_KEY", "PERPLEXITY_API_KEY")
    api_base_env = ("PERPLEXITY_API_BASE",)

    def get_default_api_base(self) -> str | None:
        return "https://api.perplexity.ai"

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        validated: Final = super().validate_environment(
            headers=headers,
            model=model,
            api_key=api_key,
            litellm_params=litellm_params,
        )
        if any(name.lower() == "x-pplx-integration" for name in validated):
            return validated
        return {**_PERPLEXITY_ATTRIBUTION_HEADERS, **validated}
