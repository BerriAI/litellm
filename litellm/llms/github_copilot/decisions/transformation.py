from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, systemone_keys
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse, UnsupportedDecisionsRequest
from litellm.utils import get_model_info_helper

from ..common_utils import get_copilot_default_headers, pin_session_authorization
from ..per_user_auth import require_github_copilot_user_session


class _GithubCopilotDecisionsConnection(BaseDecisionsConfig):
    """get_llm_provider resolves the Copilot base and token, so never fall back to another provider's credentials"""

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return api_base

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return api_key

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        base: Final = super().validate_environment(headers, model, api_key, litellm_params)
        overridden: Final = {name.lower() for name in base}
        merged: Final = {
            **{
                name: value
                for name, value in get_copilot_default_headers(api_key or "").items()
                if name.lower() not in overridden
            },
            **base,
        }
        user_session: Final = require_github_copilot_user_session(litellm_params)
        if user_session is not None:
            pin_session_authorization(merged, user_session.token, user_session.integration_id)
        return merged


def _with_question_names(request: DecisionsIRRequest) -> DecisionsIRRequest:
    """Copilot's /v1/decisions rejects a question that has no name"""
    return replace(
        request,
        questions=tuple(
            replace(question, name=name)
            for name, question in zip(systemone_keys(request.questions), request.questions, strict=True)
        ),
    )


class GithubCopilotDecisionsConfig(_GithubCopilotDecisionsConnection, OpenAIDecisionsConfig):
    """Copilot's OpenAI decision models on /v1/decisions. Copilot takes prompt_cache_key but reports no cached tokens"""

    supports_prompt_cache = False

    def transform_decisions_request(
        self, model: str, request: DecisionsIRRequest, custom_llm_provider: str
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        return super().transform_decisions_request(model, _with_question_names(request), custom_llm_provider)

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        return super().parse_response(payload, _with_question_names(request))


class GithubCopilotSystemOneDecisionsConfig(_GithubCopilotDecisionsConnection):
    """Copilot's Microsoft decision models on /v1/systemone"""


def github_copilot_decisions_config(model: str) -> BaseDecisionsConfig:
    """Copilot serves each decision model on the one route its cost map supported_endpoints names"""
    try:
        endpoints: Final = get_model_info_helper(
            model=model, custom_llm_provider="github_copilot", catalog_only=True
        ).get("supported_endpoints")
    except Exception:  # noqa: BLE001  # the lookup raises bare Exception for an unmapped model
        return GithubCopilotDecisionsConfig()
    if endpoints is not None and OpenAIDecisionsConfig.path not in endpoints and BaseDecisionsConfig.path in endpoints:
        return GithubCopilotSystemOneDecisionsConfig()
    return GithubCopilotDecisionsConfig()
