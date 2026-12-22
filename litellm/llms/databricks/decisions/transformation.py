from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.databricks.common_utils import DatabricksBase
from litellm.llms.databricks.decisions_endpoint import (
    ai_decide_response,
    databricks_decisions_url,
    is_ai_decide_model,
    mapping_or_none,
    validate_databricks_decisions_model,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.decisions import DecisionsIRRequest, UnsupportedDecisionsRequest


class DatabricksDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("DATABRICKS_API_KEY", "DATABRICKS_TOKEN")
    api_base_env = ("DATABRICKS_API_BASE",)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        if api_key:
            return api_key
        client_id: Final = get_secret_str("DATABRICKS_CLIENT_ID")
        client_secret: Final = get_secret_str("DATABRICKS_CLIENT_SECRET")
        if not client_id or not client_secret:
            return None
        return DatabricksBase().get_cached_oauth_m2m_token(api_base, client_id, client_secret)

    def missing_api_base_message(self, custom_llm_provider: str) -> str:
        return (
            f"api_base is required for Decisions provider '{custom_llm_provider}': set DATABRICKS_API_BASE to "
            "https://<workspace-host>/serving-endpoints"
        )

    def canonical_model(self, model: str) -> str:
        return validate_databricks_decisions_model(model)

    def get_complete_url(self, api_base: str, model: str) -> str:
        return databricks_decisions_url(api_base, model)

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        body: Final = super().transform_decisions_request(model, request, custom_llm_provider)
        if isinstance(body, UnsupportedDecisionsRequest) or not is_ai_decide_model(model):
            return body
        return MappingProxyType({key: value for key, value in body.items() if key != "model"})

    def unwrap_response(self, payload: object) -> object:
        fields: Final = mapping_or_none(payload)
        return payload if fields is None else ai_decide_response(fields)
