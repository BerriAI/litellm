from collections.abc import Mapping
from typing import Final

from litellm.llms.base_llm.decisions.message_assets import (
    IMAGE_ASSET_FORMATS,
    with_message_images_as_assets,
    with_state_images_as_assets,
)
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.types.decisions import (
    DecisionsIRChoiceQuestion,
    DecisionsIRQuestion,
    DecisionsIRRequest,
    UnsupportedDecisionsRequest,
)

_MULTI_SELECT: Final = UnsupportedDecisionsRequest(
    "Eevo multi-select choice questions (multiple: true) are not supported yet, "
    "ask a yes/no question per option instead"
)


def _is_multi_select(question: DecisionsIRQuestion) -> bool:
    return isinstance(question, DecisionsIRChoiceQuestion) and question.extra.get("multiple") not in (None, False)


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
        if any(map(_is_multi_select, request.questions)):
            return _MULTI_SELECT
        return super().transform_decisions_request(
            model, with_state_images_as_assets(with_message_images_as_assets(request)), custom_llm_provider
        )
