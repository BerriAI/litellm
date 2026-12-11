from collections.abc import Mapping
from typing import Final

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, ir_to_systemone_request
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig, ir_to_openai_request
from litellm.types.decisions import DecisionsIRRequest, UnsupportedDecisionsRequest

_MAX_QUESTIONS: Final = 64
_TOO_MANY_QUESTIONS: Final = UnsupportedDecisionsRequest(
    reason=f"Levanto Sage takes at most {_MAX_QUESTIONS} questions per request"
)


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

    def transform_decisions_request(
        self, model: str, request: DecisionsIRRequest, custom_llm_provider: str
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        if len(request.questions) > _MAX_QUESTIONS:
            return _TOO_MANY_QUESTIONS
        return ir_to_systemone_request(self.request_model(model), request)


class LevantoDecisionsConfig(LevantoSystemOneConfig, OpenAIDecisionsConfig):
    path = "/v1/decisions"
    supports_prompt_cache = False
    max_images = 1
    image_media_types = frozenset({"image/png", "image/jpeg", "image/webp"})

    def systemone_config(self) -> BaseDecisionsConfig:
        return LevantoSystemOneConfig()

    def transform_decisions_request(
        self, model: str, request: DecisionsIRRequest, custom_llm_provider: str
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        if len(request.questions) > _MAX_QUESTIONS:
            return _TOO_MANY_QUESTIONS
        return ir_to_openai_request(self.request_model(model), request)
