"""
Nebius Token Factory Chat Completions API - Transformation

This is OpenAI compatible - no translation needed / occurs
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import litellm
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.reasoning_effort_capability import declared_reasoning_efforts
from litellm.litellm_core_utils.reasoning_effort_strength import nearest_declared_reasoning_effort
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.utils import catalog_with_runtime_registrations, supports_reasoning


def _accepts_reasoning_effort(model: str) -> bool:
    if f"nebius/{model}" not in catalog_with_runtime_registrations():
        return True
    return supports_reasoning(model=model, custom_llm_provider="nebius")


def _reasoning_effort_param(effort: object, model: str, drop_params: bool) -> Mapping[str, object]:
    """Rounds onto the levels the shipped catalog row declares, never a deployment's model_info, which the router
    copies onto the shared map key and would otherwise change what sibling deployments send"""
    entry: Final = GetModelCostMap.loaded_model_cost_map().get(f"nebius/{model}")
    declared: Final = declared_reasoning_efforts(entry) if entry is not None else None
    if declared is None or not isinstance(effort, str):
        return MappingProxyType({"reasoning_effort": effort})
    accepted: Final = nearest_declared_reasoning_effort(effort, declared)
    if accepted not in declared and drop_params:
        return MappingProxyType({})
    return MappingProxyType({"reasoning_effort": accepted})


class NebiusConfig(OpenAIGPTConfig):
    API_BASE_URL: Final = "https://api.tokenfactory.nebius.com/v1"

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str("NEBIUS_API_KEY")

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        return api_base or get_secret_str("NEBIUS_API_BASE") or NebiusConfig.API_BASE_URL

    def get_models(
        self, api_key: str | None = None, api_base: str | None = None
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        model_ids: Final = self._fetch_model_ids(
            api_base=self.get_api_base(api_base), bearer_token=self.get_api_key(api_key)
        )
        return [f"nebius/{model_id}" for model_id in model_ids]

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: inherited contract
        supported_params: Final = super().get_supported_openai_params(model)
        if not _accepts_reasoning_effort(model):
            return supported_params
        return [*supported_params, "reasoning_effort"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        map max_completion_tokens param to max_tokens
        """
        supported_openai_params: Final = self.get_supported_openai_params(model=model)
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param == "reasoning_effort" and param in supported_openai_params:
                optional_params.update(
                    _reasoning_effort_param(value, model, drop_params or litellm.drop_params is True)
                )
            elif param in supported_openai_params:
                optional_params[param] = value
        return optional_params
