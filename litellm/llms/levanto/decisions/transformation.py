from collections.abc import Mapping

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig


class LevantoSystemOneConfig(BaseDecisionsConfig):
    api_key_env = ("LEVANTO_API_KEY",)
    api_base_env = ("LEVANTO_BASE_URL",)

    def get_default_api_base(self) -> str | None:
        return "https://api.levanto.ai"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return BaseDecisionsConfig.resolve_api_base(self, api_base)

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return BaseDecisionsConfig.resolve_api_key(self, api_key)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key


class LevantoDecisionsConfig(LevantoSystemOneConfig, OpenAIDecisionsConfig):
    path = "/v1/decisions"
    supports_prompt_cache = False
    max_images = 1
    image_media_types = frozenset({"image/png", "image/jpeg", "image/webp"})

    def systemone_config(self) -> BaseDecisionsConfig:
        return LevantoSystemOneConfig()
