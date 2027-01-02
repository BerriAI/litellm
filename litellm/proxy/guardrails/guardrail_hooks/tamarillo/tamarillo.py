"""Tamarillo local ONNX guardrail for LiteLLM, backed by ``tamarillo-guardrails``.

Install: ``pip install "tamarillo-guardrails[onnx]>=0.5.9"``
Source:  https://github.com/duoi-bt/tamarillo-guardrails
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Final

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.tamarillo import TamarilloGuardrailConfigModel

PACKAGE_MODULE: Final = "tamarillo_guardrails.litellm_guardrail"
MISSING_PACKAGE_MESSAGE: Final = (
    "tamarillo-guardrails>=0.5.9 is required for the Tamarillo local guardrail. "
    'Install it with: pip install "tamarillo-guardrails[onnx]>=0.5.9".'
)


def package_guardrail(package: object) -> type[CustomGuardrail] | None:
    guardrail: Final[object] = getattr(package, "TamarilloLocalGuardrail", None)
    if not isinstance(guardrail, type) or not issubclass(guardrail, CustomGuardrail):
        return None
    if guardrail.apply_guardrail is CustomGuardrail.apply_guardrail:
        return None
    return guardrail


def unavailable_package(message: str, cause: BaseException | None) -> type[CustomGuardrail]:
    class UnavailablePackage(CustomGuardrail):
        def __init__(self, **kwargs: object) -> None:
            raise ImportError(message) from cause

    return UnavailablePackage


def missing_package(import_error: ImportError | None) -> type[CustomGuardrail]:
    return unavailable_package(MISSING_PACKAGE_MESSAGE, import_error)


def broken_package(load_error: Exception) -> type[CustomGuardrail]:
    return unavailable_package(
        "tamarillo-guardrails is installed but failed to load with this LiteLLM version "
        f"({type(load_error).__name__}: {load_error}). "
        'Upgrade it with: pip install -U "tamarillo-guardrails[onnx]>=0.5.9"',
        load_error,
    )


def is_the_package_missing(import_error: ImportError) -> bool:
    package_root: Final = PACKAGE_MODULE.partition(".")[0]
    return isinstance(import_error, ModuleNotFoundError) and (import_error.name or "").partition(".")[0] == package_root


def load_base(import_module: Callable[[str], object] = importlib.import_module) -> type[CustomGuardrail]:
    try:
        package: Final = import_module(PACKAGE_MODULE)
    except ImportError as import_error:
        return missing_package(import_error) if is_the_package_missing(import_error) else broken_package(import_error)
    except Exception as load_error:  # noqa: BLE001
        return broken_package(load_error)
    return package_guardrail(package) or missing_package(None)


_Base: Final = load_base()


class TamarilloGuardrail(_Base):
    @staticmethod
    def get_config_model() -> type[TamarilloGuardrailConfigModel]:
        return TamarilloGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ]

    def scans_each_text_separately(self) -> bool:
        return False


__all__ = (
    "MISSING_PACKAGE_MESSAGE",
    "PACKAGE_MODULE",
    "TamarilloGuardrail",
    "load_base",
    "missing_package",
    "package_guardrail",
)
