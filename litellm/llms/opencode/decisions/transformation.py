import re
from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar, Final
from urllib.parse import urlparse

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.openai.decisions.transformation import OpenAIDecisionsConfig
from litellm.llms.opencode.common_utils import (
    OPENCODE_GO_PROVIDER,
    OPENCODE_PROVIDER,
    opencode_reported_cost,
)
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse, UnsupportedDecisionsRequest

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_STRING_HEADERS: Final = TypeAdapter(dict[str, str])
_OPENCODE_FAMILY_PATH: Final = re.compile(
    r"(?P<service>/inference(?:/(?:go|us))?)(?:/(?:openai|anthropic|google|systemone))?(?:/v1|/v1beta)?(?:/(?:decisions|systemone))?"
)


class _OpenCodeHop(BaseDecisionsConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER
    family: ClassVar[str] = "openai"
    api_key_env = ("OPENCODE_API_KEY",)
    api_base_env = ("OPENCODE_API_BASE",)

    def get_default_api_base(self) -> str | None:
        return "https://opencode.ai"

    def _family_base(self, api_base: str) -> str:
        normalized: Final = api_base if "://" in api_base else f"https://{api_base}"
        parsed: Final = urlparse(normalized)
        path: Final = parsed.path.rstrip("/")
        service: Final = "/inference/go" if self.llm_provider == OPENCODE_GO_PROVIDER else "/inference"
        origin: Final = f"{parsed.scheme or 'https'}://{parsed.netloc}"
        if not path:
            return f"{origin}{service}/{self.family}"
        opencode_path: Final = (
            _OPENCODE_FAMILY_PATH.fullmatch(path) if (parsed.hostname or "").lower() == "opencode.ai" else None
        )
        return f"{origin}{opencode_path['service']}/{self.family}" if opencode_path else f"{origin}{path}"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        resolved: Final = BaseDecisionsConfig.resolve_api_base(self, api_base)
        return None if resolved is None else self._family_base(resolved)

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return BaseDecisionsConfig.resolve_api_key(self, api_key)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key

    def get_complete_url(self, api_base: str, model: str) -> str:
        return super().get_complete_url(self._family_base(api_base), model)

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return _STRING_HEADERS.validate_python(
            add_provider_affinity_header(
                super().validate_environment(headers, model, api_key, litellm_params),
                litellm_params,
                "x-opencode-session",
            )
        )

    def transform_decisions_response(
        self,
        model: str,
        custom_llm_provider: str,
        raw_response: httpx.Response,
        request: DecisionsIRRequest,
    ) -> DecisionsIRResponse:
        response: Final = super().transform_decisions_response(model, custom_llm_provider, raw_response, request)
        payload: Final = _JSON_OBJECT.validate_json(raw_response.content)
        reported_cost: Final = opencode_reported_cost(payload.get("usage"), self.llm_provider)
        return replace(response, reported_cost=reported_cost) if reported_cost is not None else response

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return response.reported_cost


class _OpenCodeGoHop(_OpenCodeHop):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER
    api_key_env = ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY")
    api_base_env = ("OPENCODE_GO_API_BASE",)


class OpenCodeSystemOneConfig(_OpenCodeHop):
    family: ClassVar[str] = "systemone"
    path = "/v1/systemone"
    supports_images = True
    confidence_optional = True
    supports_safety_identifier = True
    safety_identifier_max_length = 128

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        body: Final = super().transform_decisions_request(model, request, custom_llm_provider)
        if isinstance(body, UnsupportedDecisionsRequest) or request.safety_identifier is None:
            return body
        return {**body, "safety_identifier": request.safety_identifier}


class OpenCodeGoSystemOneConfig(_OpenCodeGoHop, OpenCodeSystemOneConfig):
    pass


class OpenCodeDecisionsConfig(_OpenCodeHop, OpenAIDecisionsConfig):
    path = "/v1/decisions"

    def systemone_config(self) -> BaseDecisionsConfig:
        return OpenCodeSystemOneConfig()


class OpenCodeGoDecisionsConfig(_OpenCodeGoHop, OpenCodeDecisionsConfig):
    def systemone_config(self) -> BaseDecisionsConfig:
        return OpenCodeGoSystemOneConfig()
