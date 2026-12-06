from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.jina_ai.rerank.transformation import JinaAIRerankConfig
from litellm.secret_managers.main import get_secret_str


class CortecsRerankConfig(JinaAIRerankConfig):
    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        return join_api_base(api_base or "https://api.cortecs.ai/v1", "rerank")

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        key: Final = api_key or get_secret_str("CORTECS_API_KEY")
        if not key:
            raise ValueError("Cortecs API key not found. Pass api_key or set CORTECS_API_KEY.")
        default_headers: Final = {
            "authorization": f"Bearer {key}",
            "accept": "application/json",
            "content-type": "application/json",
        }
        caller_headers: Final = {name: value for name, value in headers.items() if name.lower() not in default_headers}
        return {**caller_headers, **default_headers}
