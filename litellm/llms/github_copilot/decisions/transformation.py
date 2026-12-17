from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig, systemone_keys
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse, UnsupportedDecisionsRequest

from ..common_utils import DEFAULT_GITHUB_COPILOT_API_BASE, get_copilot_default_headers
from ..per_user_auth import require_github_copilot_user_session

_SYSTEMONE_ENDPOINT: Final = "/v1/systemone"
_DECISIONS_ENDPOINT: Final = "/v1/decisions"
_ENDPOINTS_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])


def _supported_endpoints(model: str) -> tuple[str, ...]:
    try:
        endpoints: Final = litellm.get_model_info(model=model, custom_llm_provider="github_copilot").get(
            "supported_endpoints"
        )
    except Exception:  # noqa: BLE001  # get_model_info raises bare Exception for an unmapped model
        return ()
    try:
        return _ENDPOINTS_ADAPTER.validate_python(endpoints or ())
    except ValidationError:
        return ()


def _copilot_headers(
    headers: Mapping[str, str], model: str, api_key: str | None, litellm_params: Mapping[str, object]
) -> Mapping[str, str]:
    session: Final = require_github_copilot_user_session(litellm_params)
    token: Final = session.token if session is not None else api_key
    if not token:
        raise litellm.AuthenticationError(
            message="GitHub Copilot API key is required. Please authenticate via OAuth Device Flow.",
            model=model,
            llm_provider="github_copilot",
        )
    pinned_integration_id: Final = session.integration_id if session is not None else None
    protected: Final = frozenset(
        {"authorization", "content-type", *(("copilot-integration-id",) if pinned_integration_id else ())}
    )
    return {
        **get_copilot_default_headers(token),
        **{name: value for name, value in headers.items() if name.lower() not in protected},
        **({"copilot-integration-id": pinned_integration_id} if pinned_integration_id else {}),
    }


def _with_unique_question_names(request: DecisionsIRRequest) -> DecisionsIRRequest:
    """Copilot's /v1/decisions answers a question without a name with a bare 400, so every question gets one."""
    return replace(
        request,
        questions=tuple(
            replace(question, name=name)
            for name, question in zip(systemone_keys(request.questions), request.questions, strict=True)
        ),
    )


class GithubCopilotDecisionsConfig(OpenAIDecisionsConfig):
    """GitHub Copilot decision models served on Copilot's OpenAI-format /v1/decisions route"""

    api_key_required = False

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return api_base or DEFAULT_GITHUB_COPILOT_API_BASE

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
        return _copilot_headers(headers, model, api_key, litellm_params)

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        return super().transform_decisions_request(model, _with_unique_question_names(request), custom_llm_provider)

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        return super().parse_response(payload, _with_unique_question_names(request))


class GithubCopilotSystemOneConfig(BaseDecisionsConfig):
    """GitHub Copilot decision models served on Copilot's System One /v1/systemone route"""

    path = _SYSTEMONE_ENDPOINT
    api_key_required = False

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return api_base or DEFAULT_GITHUB_COPILOT_API_BASE

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return _copilot_headers(headers, model, api_key, litellm_params)


def github_copilot_decisions_config(model: str) -> BaseDecisionsConfig:
    """Pick Copilot's wire format from the model's cost map ``supported_endpoints``, defaulting to /v1/decisions."""
    endpoints: Final = _supported_endpoints(model)
    if _SYSTEMONE_ENDPOINT in endpoints and _DECISIONS_ENDPOINT not in endpoints:
        return GithubCopilotSystemOneConfig()
    return GithubCopilotDecisionsConfig()
