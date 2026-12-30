from collections.abc import Mapping, Sequence
from typing import Final

from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.openai.image_edit.transformation import OpenAIImageEditConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import FileTypes

# HIPS answers 400 to a field it does not serve, so these OpenAI edit params are not offered.
PARAMS_HIPS_DOES_NOT_ACCEPT: Final = frozenset({"background", "input_fidelity", "markup", "partial_images", "quality"})


class HipsImageEditConfig(OpenAIImageEditConfig):
    """POST /v1/images/edits on HIPS takes OpenAI's multipart form."""

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseImageEditConfig contract
        return [
            param for param in super().get_supported_openai_params(model) if param not in PARAMS_HIPS_DOES_NOT_ACCEPT
        ]

    def uses_json_body(
        self,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
    ) -> bool:
        return False

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseImageEditConfig contract
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,  # mutable-ok: BaseImageEditConfig contract
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseImageEditConfig contract
        # No fallback to the OpenAI key: that one belongs to another service.
        resolved_key: Final = api_key or get_secret_str("HIPS_API_KEY")
        if resolved_key is None:
            raise AuthenticationError(message="Set HIPS_API_KEY or pass api_key", llm_provider="hips", model=model)
        return {**headers, "Authorization": f"Bearer {resolved_key}"}

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: BaseImageEditConfig contract
    ) -> str:
        resolved_api_base: Final = api_base or get_secret_str("HIPS_API_BASE") or "https://ai.hips.com/v1"
        return ensure_api_route(resolved_api_base, "images/edits")
