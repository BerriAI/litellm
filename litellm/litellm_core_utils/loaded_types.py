"""Type checks against classes whose modules may not be imported yet. A value cannot be an instance of a class
that was never imported, so these answer without importing it."""

import sys
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    TypeGuard,  # noqa: TID251  # each guard below is backed by a real isinstance against the loaded class
)

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig


def loaded_class(module_path: str, class_name: str) -> type | None:
    module: Final = sys.modules.get(module_path)
    if module is None:
        return None
    found: Final = MappingProxyType(vars(module)).get(class_name)
    return found if isinstance(found, type) else None


def is_instance_of_loaded(value: object, module_path: str, class_name: str) -> bool:
    found: Final = loaded_class(module_path, class_name)
    return found is not None and isinstance(value, found)


def is_custom_guardrail(value: object) -> "TypeGuard[CustomGuardrail]":
    return is_instance_of_loaded(value, "litellm.integrations.custom_guardrail", "CustomGuardrail")


def is_azure_ai_studio_config(value: object) -> "TypeGuard[AzureAIStudioConfig]":
    return is_instance_of_loaded(value, "litellm.llms.azure_ai.chat.transformation", "AzureAIStudioConfig")
