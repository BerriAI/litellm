from collections.abc import Sequence
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.anthropic_inference_hooks.scan import (
    GuardrailProblem,
    UncallableGuardrail,
    UnknownGuardrail,
    active_guardrails,
    select_guardrails,
)
from litellm.types.proxy.guardrails.anthropic_inference_hooks import AnthropicInferenceHooksSettings


class InferenceHooksRegistry:
    def __init__(self) -> None:
        self._settings: AnthropicInferenceHooksSettings | None = None

    def set(self, settings: AnthropicInferenceHooksSettings | None) -> None:
        self._settings = settings

    def get(self) -> AnthropicInferenceHooksSettings | None:
        return self._settings


INFERENCE_HOOKS_REGISTRY: Final = InferenceHooksRegistry()


def _described(problem: GuardrailProblem) -> str:
    match problem:
        case UnknownGuardrail(name=name):
            return f"'{name}' is not a guardrail loaded from the config file's guardrails list"
        case UncallableGuardrail(name=name, class_name=class_name):
            return f"'{name}' ({class_name}) has no apply_guardrail, so it cannot check a prompt outside an LLM call"


def parse_inference_hooks_settings(
    raw_settings: object, active: Sequence[CustomGuardrail] | None = None
) -> AnthropicInferenceHooksSettings | None:
    """Parse ``general_settings.anthropic_inference_hooks``. Raises when a listed guardrail is not loaded, or when a
    loaded guardrail the route runs has no ``apply_guardrail``. A ``default_on`` guardrail that failed to load is not
    seen here."""
    if raw_settings is None:
        return None
    settings: Final = AnthropicInferenceHooksSettings.model_validate(raw_settings)
    selected: Final = select_guardrails(settings, active_guardrails() if active is None else active)
    problems: Final = tuple(problem for problem in selected if not isinstance(problem, CustomGuardrail))
    if problems:
        raise ValueError(f"general_settings.anthropic_inference_hooks: {'; '.join(map(_described, problems))}")
    if not selected:
        verbose_proxy_logger.warning(
            "general_settings.anthropic_inference_hooks is set but no guardrail is listed on it or runs by default on "
            "prompts, so every prompt and tool call Anthropic sends is allowed unchecked"
        )
    return settings
