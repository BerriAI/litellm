"""
Nebius Token Factory Chat Completions API - Transformation

This is OpenAI compatible - no translation needed / occurs
"""

from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Final

import litellm
from litellm.litellm_core_utils.reasoning_effort_capability import (
    configured_reasoning_effort_rounding,
    declared_reasoning_efforts_for_map_key,
)
from litellm.litellm_core_utils.reasoning_effort_strength import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORT_STRENGTH_RANK,
    ReasoningEffortRounding,
    nearest_declared_reasoning_effort,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.utils import catalog_with_runtime_registrations

_NO_PARAM: Final[Mapping[str, object]] = MappingProxyType({})
_LEVELS_EVERY_CHAT_MODEL_ACCEPTS: Final = ("low", "medium", "high")


def _catalog_key(model: str) -> str:
    return f"nebius/{model.removeprefix('nebius/')}"


def _accepts_reasoning_effort(model: str) -> bool:
    """Reads the catalog row itself, never a deployment's model_info, which the router copies onto the shared map key
    and would otherwise refuse reasoning_effort on every sibling deployment of the model"""
    row: Final = catalog_with_runtime_registrations().get(_catalog_key(model))
    return row is None or row.get("supports_reasoning") is True


def _effort_level(effort: object) -> object:
    match effort:
        case {"effort": str(level)}:
            return level
        case Mapping():
            return None
        case _:
            return effort


def _levels_to_round_onto(
    model: str, only_safe_levels: bool, deployment_levels: Sequence[str] | None
) -> Sequence[str] | None:
    key: Final = _catalog_key(model)
    if key in catalog_with_runtime_registrations():
        return declared_reasoning_efforts_for_map_key(key)
    if deployment_levels is not None:
        return deployment_levels
    return _LEVELS_EVERY_CHAT_MODEL_ACCEPTS if only_safe_levels else None


def _reasoning_effort_param(
    effort: object,
    model: str,
    drop_params: bool,
    rounding: ReasoningEffortRounding,
    deployment_levels: Sequence[str] | None,
    sent_as_asked: bool,
) -> Mapping[str, object]:
    """Rounds onto the levels the catalog row declares, for the same sibling reason as _accepts_reasoning_effort"""
    level: Final = _effort_level(effort)
    if level == DEFAULT_REASONING_EFFORT:
        return _NO_PARAM
    if not isinstance(level, str):
        return _NO_PARAM if drop_params else MappingProxyType({"reasoning_effort": effort})
    declared: Final = _levels_to_round_onto(model, drop_params and not sent_as_asked, deployment_levels)
    if declared is None:
        recognized: Final = level == "none" or level in REASONING_EFFORT_STRENGTH_RANK
        return _NO_PARAM if drop_params and not recognized else MappingProxyType({"reasoning_effort": level})
    accepted: Final = nearest_declared_reasoning_effort(level, declared, rounding)
    if accepted not in declared and drop_params:
        return _NO_PARAM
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
        reasoning_effort_rounding: ReasoningEffortRounding | None = None,
        declared_reasoning_efforts: Sequence[str] | None = None,
        allowed_openai_params: Collection[str] = (),
    ) -> dict[str, object]:
        """
        map max_completion_tokens param to max_tokens
        """
        supported_openai_params: Final = self.get_supported_openai_params(model=model)
        rounding: Final = reasoning_effort_rounding or configured_reasoning_effort_rounding()
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param == "reasoning_effort" and param in supported_openai_params:
                optional_params.update(
                    _reasoning_effort_param(
                        value,
                        model,
                        drop_params or litellm.drop_params is True,
                        rounding,
                        declared_reasoning_efforts,
                        sent_as_asked=param in allowed_openai_params,
                    )
                )
            elif param in supported_openai_params:
                optional_params[param] = value
        return optional_params
