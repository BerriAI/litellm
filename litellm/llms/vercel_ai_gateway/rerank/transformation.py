from collections.abc import Mapping
from typing import Final
from urllib.parse import urlsplit

import httpx

from litellm.llms.cohere.rerank_v2.transformation import CohereRerankV2Config
from litellm.llms.vercel_ai_gateway.common_utils import VercelAIGatewayException
from litellm.types.rerank import RerankBilledUnits
from litellm.types.utils import ModelInfo


class VercelAIGatewayRerankConfig(CohereRerankV2Config):
    """Use the Cohere payload with Gateway's v1 endpoint for structured documents."""

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        base: Final = urlsplit(api_base or "https://ai-gateway.vercel.sh")
        path: Final = base.path.rstrip("/")
        if path.endswith("/v1/rerank"):
            return base._replace(path=path).geturl()
        suffix: Final = "/rerank" if path.endswith("/v1") else "/v1/rerank"
        return base._replace(path=f"{path}{suffix}").geturl()

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: dict[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        auth: Final = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return {"Content-Type": "application/json", **auth, **headers}

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> VercelAIGatewayException:
        response_headers: Final = (
            headers
            if isinstance(headers, httpx.Headers)
            else httpx.Headers({key: str(value) for key, value in headers.items()})
        )
        return VercelAIGatewayException(message=error_message, status_code=status_code, headers=response_headers)

    def calculate_rerank_cost(
        self,
        model: str,
        custom_llm_provider: str | None = None,
        billed_units: RerankBilledUnits | None = None,
        model_info: ModelInfo | None = None,
    ) -> tuple[float, float]:
        rate: Final = model_info.get("input_cost_per_token") if model_info is not None else None
        if rate is None:
            return super().calculate_rerank_cost(model, custom_llm_provider, billed_units, model_info)
        if billed_units is None:
            return 0.0, 0.0
        input_tokens: Final = billed_units.get("input_tokens")
        billed_tokens: Final = input_tokens if input_tokens is not None else billed_units.get("total_tokens")
        return rate * (billed_tokens or 0), 0.0
