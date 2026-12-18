"""Switches for the cost features that ship before they are launched.

Spend reconciliation against provider bills stays in the build but is off until
``LITELLM_ENABLE_SPEND_RECONCILIATION`` is true, and prompt cache alerts until
``LITELLM_ENABLE_PROMPT_CACHE_ALERTS`` is true. The dashboard reads the same answers from ``/get/ui_settings`` as
``enable_spend_reconciliation`` and ``enable_prompt_cache_alerts``.
"""

from typing import Final

from litellm.secret_managers.main import get_secret_bool

SPEND_RECONCILIATION_ENV_VAR: Final = "LITELLM_ENABLE_SPEND_RECONCILIATION"
PROMPT_CACHE_ALERTS_ENV_VAR: Final = "LITELLM_ENABLE_PROMPT_CACHE_ALERTS"


def _disabled_detail(env_var: str) -> str:
    return f"This feature is experimental and disabled. Set {env_var}=true to enable it."


SPEND_RECONCILIATION_DISABLED_DETAIL: Final = _disabled_detail(SPEND_RECONCILIATION_ENV_VAR)
PROMPT_CACHE_ALERTS_DISABLED_DETAIL: Final = _disabled_detail(PROMPT_CACHE_ALERTS_ENV_VAR)


def spend_reconciliation_flag_enabled() -> bool:
    return get_secret_bool(SPEND_RECONCILIATION_ENV_VAR, False) is True


def prompt_cache_alerts_flag_enabled() -> bool:
    return get_secret_bool(PROMPT_CACHE_ALERTS_ENV_VAR, False) is True
