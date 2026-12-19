"""Raivana as a LiteLLM guardrail, backed by the ``raivana`` PyPI package.

Install: ``pip install "raivana>=0.3.2"``
Source:  https://github.com/michaelcgood/raivana
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Final

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.guardrails.guardrail_hooks.raivana import RaivanaGuardrailConfigModel

PACKAGE_MODULE: Final = "raivana.litellm_guardrail"
MISSING_PACKAGE_MESSAGE: Final = (
    'raivana>=0.3.2 is required for the Raivana guardrail. Install it with: pip install "raivana>=0.3.2". '
    "The LiteLLM Docker image does not include it."
)


def package_guardrail(package: object) -> type[CustomGuardrail] | None:
    guardrail: Final[object] = getattr(package, "RaivanaGuardrail", None)
    if not isinstance(guardrail, type):
        return None
    return guardrail if issubclass(guardrail, CustomGuardrail) else None


def unavailable_package(message: str, cause: BaseException | None) -> type[CustomGuardrail]:
    class UnavailablePackage(CustomGuardrail):
        def __init__(self, **kwargs: object) -> None:  # kwargs-ok: mirrors the package constructor, only raises
            raise ImportError(message) from cause

    return UnavailablePackage


def broken_package(load_error: Exception) -> type[CustomGuardrail]:
    return unavailable_package(
        "raivana is installed but its LiteLLM guardrail failed to load with this LiteLLM version "
        f"({type(load_error).__name__}: {load_error}). "
        'Upgrade it with: pip install -U "raivana>=0.3.2"',
        load_error,
    )


def is_the_package_missing(import_error: ImportError) -> bool:
    missing: Final = import_error.name or ""
    return isinstance(import_error, ModuleNotFoundError) and missing in ("raivana", PACKAGE_MODULE)


def load_base(import_module: Callable[[str], object] = importlib.import_module) -> type[CustomGuardrail]:
    try:
        package: Final = import_module(PACKAGE_MODULE)
    except ImportError as import_error:
        if is_the_package_missing(import_error):
            return unavailable_package(MISSING_PACKAGE_MESSAGE, import_error)
        return broken_package(import_error)
    except Exception as load_error:  # noqa: BLE001  # a broken third-party install must not break the guardrail routes
        return broken_package(load_error)
    return package_guardrail(package) or unavailable_package(MISSING_PACKAGE_MESSAGE, None)


_Base: Final = load_base()


class RaivanaGuardrail(_Base):
    @staticmethod
    def get_config_model() -> type[RaivanaGuardrailConfigModel]:
        return RaivanaGuardrailConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: CustomGuardrail's signature
        return [GuardrailEventHooks.post_call]


__all__ = (
    "MISSING_PACKAGE_MESSAGE",
    "PACKAGE_MODULE",
    "RaivanaGuardrail",
    "load_base",
    "package_guardrail",
)
