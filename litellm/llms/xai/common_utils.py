import re
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.url_utils import ensure_api_route, join_api_base
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ProviderSpecificModelInfo

USD_TICKS_PER_DOLLAR: Final = 10_000_000_000
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_VALUES: Final = TypeAdapter(Iterable[object], config=ConfigDict(hide_input_in_errors=True))
_MODEL_ID: Final = TypeAdapter(str, config=ConfigDict(strict=True, hide_input_in_errors=True))
_GROK_VERSION: Final = re.compile(r"grok-(\d{1,4})(?:\.(\d{1,4}))?")
# api.x.ai answered 400 to reasoning_effort none on grok-4.5, 4.6, 4.7 and grok-build-latest, and 200 on grok-4.3,
# grok-4.20-multi-agent, and grok-4-latest, which it serves with grok-4.3, checked 2026-12-26 and 2026-12-30. xAI numbers
# versions as decimals, so grok-4.20 (released between grok-4.1 and grok-4.3) reads as 4.2
_FIRST_GROK_REFUSING_REASONING_EFFORT_NONE: Final = Decimal("4.5")


def _grok_version(model: str) -> re.Match[str] | None:
    return _GROK_VERSION.match(model.rsplit("/", 1)[-1].lower())


def xai_takes_reasoning_effort_none(model: str, deployment_model_info: object = None) -> bool:
    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_reasoning_effort_levels

    declared_levels: Final = deployment_reasoning_effort_levels(deployment_model_info)
    if declared_levels is not None:
        return "none" in declared_levels
    own_info: Final = as_str_mapping(deployment_model_info) or {}
    declared_none: Final = own_info.get("supports_none_reasoning_effort")
    if isinstance(declared_none, bool):
        return declared_none
    base_model: Final = own_info.get("base_model")
    version: Final = (_grok_version(base_model) if isinstance(base_model, str) else None) or _grok_version(model)
    return (
        version is not None and Decimal(f"{version[1]}.{version[2] or 0}") < _FIRST_GROK_REFUSING_REASONING_EFFORT_NONE
    )


def xai_reported_cost_in_usd(cost_in_usd_ticks: object) -> float | None:
    """xAI bills in ticks of a dollar: https://docs.x.ai/developers/cost-tracking"""
    if not isinstance(cost_in_usd_ticks, int) or isinstance(cost_in_usd_ticks, bool):
        return None
    if cost_in_usd_ticks < 0:
        return None
    return cost_in_usd_ticks / USD_TICKS_PER_DOLLAR


_SERVED_AS_GROK_4_3: Final = re.compile(r"grok-[34](?![.\d])")


def xai_served_model(model: str) -> str:
    """The model xAI answers a request for `model` with, grok-4.3 for every grok-3 and grok-4 name it retired:
    https://docs.x.ai/developers/migration/may-15-retirement"""
    return "grok-4.3" if _SERVED_AS_GROK_4_3.match(model) else model


class XAIModelInfo(BaseLLMModelInfo):
    def get_provider_info(
        self,
        model: str,
    ) -> ProviderSpecificModelInfo | None:
        """
        Default values all models of this provider support.
        """
        return {
            "supports_web_search": True,
        }

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"

        # Ensure Content-Type is set to application/json
        if "content-type" not in headers and "Content-Type" not in headers:
            headers["Content-Type"] = "application/json"

        return headers

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        return api_base or get_secret_str("XAI_API_BASE") or "https://api.x.ai"

    @staticmethod
    def get_api_key(
        api_key: str | None = None,
        legacy_generic_before_env: bool = False,
    ) -> str | None:
        """
        Resolve xAI API keys while preserving endpoint-specific legacy order.

        Chat uses xai_key before XAI_API_KEY without adding a generic
        litellm.api_key fallback. Responses and realtime historically
        preferred litellm.api_key over XAI_API_KEY, so those paths opt into
        the legacy order with legacy_generic_before_env=True. In both modes,
        the provider-specific litellm.xai_key takes precedence over fallbacks.
        """
        if legacy_generic_before_env:
            return api_key or litellm.xai_key or litellm.api_key or get_secret_str("XAI_API_KEY")

        return api_key or litellm.xai_key or get_secret_str("XAI_API_KEY")

    @staticmethod
    def get_base_model(model: str) -> str | None:
        return model.replace("xai/", "")

    def get_token_counter(self) -> BaseTokenCounter | None:
        from litellm.llms.xai.count_tokens.token_counter import XAITokenCounter

        return XAITokenCounter()

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        api_base = self.get_api_base(api_base)
        api_key = self.get_api_key(api_key)
        if api_base is None or api_key is None:
            raise ValueError(
                "XAI API base or key is not set. Set XAI_API_BASE and provide an xAI API key via api_key, litellm.xai_key, or XAI_API_KEY."
            )
        response: Final = litellm.module_level_client.get(
            url=join_api_base(ensure_api_route(api_base, "v1"), "models"),
            headers={"Authorization": f"Bearer {api_key}"},
        )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            raise Exception(
                f"Failed to fetch models from XAI. Status code: {response.status_code}, Response: {response.text}"
            )

        models: Final = _JSON_VALUES.validate_python(_JSON_OBJECT.validate_python(response.json())["data"])

        litellm_model_names: Final[list[str]] = []
        for model in models:
            stripped_model_name = _MODEL_ID.validate_python(_JSON_OBJECT.validate_python(model)["id"])
            litellm_model_name = "xai/" + stripped_model_name
            litellm_model_names.append(litellm_model_name)
        return litellm_model_names
