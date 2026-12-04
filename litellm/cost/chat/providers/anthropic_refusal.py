from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm.cost.shared.constants import NO_HIDDEN_PARAMS as _NO_HIDDEN_PARAMS
from litellm.cost.shared.model_resolution import get_provider_for_cost_calc as _get_provider_for_cost_calc
from litellm.cost.shared.rust_pricing import hidden_params_of as _hidden_params_of
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.types.utils import Usage
from litellm.utils import ModelResponse


class _DumpedChatMessage(TypedDict, total=False):
    provider_specific_fields: ReadOnly[Mapping[str, object] | None]


class _DumpedChatChoice(TypedDict, total=False):
    message: ReadOnly[_DumpedChatMessage]


_DUMPED_CHAT_CHOICES: Final[TypeAdapter[Sequence[_DumpedChatChoice]]] = TypeAdapter(Sequence[_DumpedChatChoice])


_USAGE_ITERATIONS: Final[TypeAdapter[Sequence[object] | None]] = TypeAdapter(Sequence[object] | None)


def _stop_fields_of(completion_response: object) -> Mapping[str, object]:
    """The Anthropic ``stop_reason`` and ``stop_details`` of a response: a Messages body carries them itself, a chat
    completion on its first choice's ``provider_specific_fields``."""
    if isinstance(completion_response, ModelResponse):
        message: Final = next((choice.message for choice in completion_response.choices), None)
        return as_str_mapping(attribute_or_none(message, "provider_specific_fields")) or _NO_HIDDEN_PARAMS
    body: Final = as_str_mapping(completion_response) or _NO_HIDDEN_PARAMS
    if "choices" not in body:
        return body
    try:
        choices: Final = _DUMPED_CHAT_CHOICES.validate_python(body["choices"])
    except ValidationError:
        return _NO_HIDDEN_PARAMS
    return next((choice.get("message", {}).get("provider_specific_fields") for choice in choices), None) or (
        _NO_HIDDEN_PARAMS
    )


def is_unbilled_anthropic_refusal(
    completion_response: object, model: str | None, custom_llm_provider: str | None, usage: Usage | None
) -> bool:
    if usage is None:
        return False
    hidden_params: Final = _hidden_params_of(completion_response)
    hidden_provider: Final = hidden_params.get("custom_llm_provider")
    provider: Final = _get_provider_for_cost_calc(
        model=model,
        custom_llm_provider=custom_llm_provider or (hidden_provider if isinstance(hidden_provider, str) else None),
    )
    if provider != "anthropic":
        return False
    from litellm.cost.chat.providers.anthropic import is_unbilled_refusal as is_unbilled_anthropic_refusal
    from litellm.litellm_core_utils.core_helpers import UPSTREAM_BILLS_REFUSALS_HIDDEN_PARAM

    if hidden_params.get(UPSTREAM_BILLS_REFUSALS_HIDDEN_PARAM) is True:
        return False
    try:
        attempts: Final = _USAGE_ITERATIONS.validate_python(attribute_or_none(usage, "iterations"))
    except ValidationError:
        return False
    if attempts is not None and len(attempts) > 1:
        return False
    return is_unbilled_anthropic_refusal(_stop_fields_of(completion_response), usage.completion_tokens or 0)
