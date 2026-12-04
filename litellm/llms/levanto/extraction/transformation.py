from collections.abc import Mapping
from typing import Final

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.extraction.transformation import BaseExtractionConfig
from litellm.types.extraction import ExtractionRequestBody

_PATH: Final = "/api/alpha/extractions"
_SENT_OPTIONS: Final = frozenset({"return_state_text", "candidates"})
_DROPPED_OPTIONS: Final = frozenset({"include_quantiles"})


class LevantoExtractionConfig(BaseExtractionConfig):
    api_key_env = ("LEVANTO_API_KEY",)
    api_base_env = ("LEVANTO_BASE_URL",)

    def get_default_api_base(self) -> str | None:
        return "https://api.levanto.ai"

    def get_complete_url(self, api_base: str, model: str) -> str:
        return join_api_base(api_base.rstrip("/").removesuffix("/v1"), _PATH)

    def transform_extraction_request(self, model: str, request: ExtractionRequestBody) -> Mapping[str, object]:
        if request.images:
            raise litellm.BadRequestError(
                message="Levanto extraction reads text only. Send the document as text in `state`, without images",
                model=model,
                llm_provider="levanto",
            )
        body: Final = request.model_dump(mode="json", exclude_unset=True, exclude={"images", "options"})
        options: Final = {} if request.options is None else request.options.model_dump(mode="json", exclude_none=True)
        unknown: Final = sorted(options.keys() - _SENT_OPTIONS - _DROPPED_OPTIONS)
        if unknown:
            raise litellm.BadRequestError(
                message=(
                    f"Levanto extraction does not support options {unknown}. Supported options: {sorted(_SENT_OPTIONS)}"
                ),
                model=model,
                llm_provider="levanto",
            )
        return {
            **body,
            **{name: value for name, value in options.items() if name in _SENT_OPTIONS},
            "model": self.request_model(model),
        }
