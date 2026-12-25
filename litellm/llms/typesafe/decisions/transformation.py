from collections.abc import Mapping
from typing import Final

from litellm.constants import TYPESAFE_DANGER_ZONE_HEADER_PREFIX
from litellm.llms.base_llm.decisions.message_assets import (
    IMAGE_ASSET_FORMATS,
    with_message_images_as_assets,
    with_state_images_as_assets,
)
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, DecisionsInputLimits
from litellm.types.decisions import (
    DecisionsIRMessages,
    DecisionsIRRequest,
    DecisionsIRState,
    UnsupportedDecisionsRequest,
)

_IMAGES_HEADER: Final = f"{TYPESAFE_DANGER_ZONE_HEADER_PREFIX}images"
_LONG_CONTEXT_HEADER: Final = f"{TYPESAFE_DANGER_ZONE_HEADER_PREFIX}long-context"


class TypeSafeDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("TYPESAFE_API_KEY",)
    api_base_env = ("TYPESAFE_API_BASE",)
    image_media_types = frozenset(IMAGE_ASSET_FORMATS)
    inlines_remote_images = True
    sends_images_as_assets = True

    def get_default_api_base(self) -> str | None:
        return "https://api.typesafe.ai"

    def get_input_limits(
        self, model: str, custom_llm_provider: str, headers: Mapping[str, str]
    ) -> DecisionsInputLimits:
        long_context_values: Final = tuple(
            value.strip().lower() for name, value in headers.items() if name.lower() == _LONG_CONTEXT_HEADER
        )
        if long_context_values and all(value == "true" for value in long_context_values):
            return DecisionsInputLimits(max_request_tokens=262144, max_question_tokens=262144)
        return DecisionsInputLimits(max_request_tokens=65536, max_question_tokens=32768)

    def supports_images_in(
        self, decision_input: DecisionsIRState | DecisionsIRMessages, headers: Mapping[str, str]
    ) -> bool:
        return self.supports_assets(headers)

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return any(
            name.lower() == _IMAGES_HEADER and value.strip().lower() == "true" for name, value in headers.items()
        )

    def supports_box_questions(
        self, model: str, custom_llm_provider: str, headers: Mapping[str, str], deployment_flag: bool | None
    ) -> bool:
        return self.supports_assets(headers) and super().supports_box_questions(
            model, custom_llm_provider, headers, deployment_flag
        )

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        return super().transform_decisions_request(
            model, with_state_images_as_assets(with_message_images_as_assets(request)), custom_llm_provider
        )
