from collections.abc import Mapping
from typing import Final

from litellm.llms.base_llm.decisions.message_assets import (
    IMAGE_ASSET_FORMATS,
    with_message_images_as_assets,
    with_state_images_as_assets,
)
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.types.decisions import DecisionsIRRequest, UnsupportedDecisionsRequest


class EevoDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("EEVO_API_KEY",)
    api_base_env = ("EEVO_API_BASE",)
    supports_images = True
    image_media_types = frozenset(IMAGE_ASSET_FORMATS)
    inlines_remote_images = True

    def get_default_api_base(self) -> str | None:
        return "https://eevo.io/api"

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return True

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        named: Final = with_state_images_as_assets(with_message_images_as_assets(request))
        if isinstance(named, UnsupportedDecisionsRequest):
            return named
        return super().transform_decisions_request(model, named, custom_llm_provider)
